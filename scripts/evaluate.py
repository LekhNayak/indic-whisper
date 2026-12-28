"""Score one model on clip files. The same code and settings run before and after training.

    python scripts/evaluate.py --model openai/whisper-small --name small --out results/baseline
    python scripts/evaluate.py --model models/after --name after_int8 --ct2     (compressed version)

Writes <name>.csv (every reference and prediction), <name>_summary.csv and <name>_silence.csv.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

import asr
from audio import MAX_SECONDS, RATE, from_flac, open_clips, split
from normalize import LANGS, error_counts, normalize

SETS = ("test_fleurs", "test_indicvoices")


def batched_whisper(path, batch, workers):
    """Hugging Face model -> function(wavs, langs) -> texts."""
    gpu = torch.cuda.is_available()
    model, extractor, tok = asr.load(path, torch.float16 if gpu else torch.float32, "cuda" if gpu else "cpu")
    model.eval()
    torch.manual_seed(0)  # retries use randomness; this makes every run repeatable

    class Feats(torch.utils.data.Dataset):
        def __init__(self, load, n):
            self.load, self.n = load, n

        def __len__(self):
            return self.n

        def __getitem__(self, i):
            wav, lang = self.load(i)
            return torch.from_numpy(asr.features(extractor, wav)), lang

    def run(load, n):
        texts = []
        for feats, langs in torch.utils.data.DataLoader(Feats(load, n), batch_size=batch, num_workers=workers):
            ids = asr.transcribe(model, tok, feats.to(model.device, model.dtype), langs)
            texts += tok.batch_decode(ids, skip_special_tokens=True)
        return texts
    return run


def compressed_whisper(path, device):
    from compressed import load_compressed, transcribe_piece
    model = load_compressed(path, device)
    return lambda load, n: [transcribe_piece(model, *load(i), beam_size=1) for i in range(n)]


def pieces_per_clip(clips, lang):
    return [len(split(from_flac(c["audio"]), lang)) if c["duration"] > MAX_SECONDS[lang] else 1 for c in clips]


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig so Excel shows Indian scripts
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    run = compressed_whisper(a.model, a.device) if a.ct2 else batched_whisper(a.model, a.batch, a.workers)
    rows, summary = [], []
    for name in a.sets:
        for lang in a.langs:
            clips = open_clips(Path(a.data) / f"{name}_{lang}.arrow")
            # Similar lengths together, so one long clip does not slow a whole batch.
            order = np.argsort(clips["duration"])[:a.limit or None].tolist()
            clips = clips.select(order)
            start = time.time()
            pieces = [(i, k) for i, n in enumerate(pieces_per_clip(clips, lang)) for k in range(n)]
            texts = [""] * len(clips)
            for (i, _), text in zip(pieces, run(lambda n: (split(from_flac(clips[pieces[n][0]]["audio"]), lang)[pieces[n][1]], lang), len(pieces))):
                texts[i] = f"{texts[i]} {text.strip()}".strip()
            seconds, audio_seconds = time.time() - start, sum(clips["duration"])
            part = []
            for clip, text in zip(clips.remove_columns("audio"), texts):
                ref, hyp = normalize(clip["text"], lang), normalize(text, lang)
                part.append(dict(model=a.name, test_set=name, lang=lang, id=clip["id"], cluster=clip["cluster"],
                                 duration=round(clip["duration"], 2), reference=clip["text"], prediction=text,
                                 reference_scored=ref, prediction_scored=hyp, **error_counts(ref, hyp),
                                 raw_word_errors=error_counts(clip["text"], text)["word_errors"], raw_ref_words=len(clip["text"].split())))
            total = lambda k: sum(r[k] for r in part)
            summary.append(dict(model=a.name, test_set=name, lang=lang, clips=len(part), split_clips=len(pieces) - len({i for i, _ in pieces}),
                                wer=round(100 * total("word_errors") / total("ref_words"), 2),
                                cer=round(100 * total("char_errors") / total("ref_chars"), 2),
                                raw_wer=round(100 * total("raw_word_errors") / total("raw_ref_words"), 2),
                                runaway_clips=sum(len(r["prediction_scored"].split()) > 2 * r["ref_words"] + 5 for r in part),
                                seconds=round(seconds, 1), audio_seconds_per_second=round(audio_seconds / seconds, 1)))
            rows += part
            print(summary[-1], flush=True)
            write(out / f"{a.name}.csv", rows)
            write(out / f"{a.name}_summary.csv", summary)
    # A good model writes nothing, or almost nothing, for silence and plain noise.
    rng = np.random.default_rng(0)
    empty = {"silence": np.zeros(5 * RATE, np.float32), "quiet_noise": rng.normal(0, 0.003, 5 * RATE).astype(np.float32),
             "loud_noise": rng.normal(0, 0.05, 5 * RATE).astype(np.float32)}
    cases = [(k, v, lang) for k, v in empty.items() for lang in a.langs]
    texts = run(lambda i: (cases[i][1], cases[i][2]), len(cases))
    write(out / f"{a.name}_silence.csv", [dict(model=a.name, sound=c[0], lang=c[2], invented_text=t.strip()) for c, t in zip(cases, texts)])


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results/eval")
    p.add_argument("--sets", nargs="+", default=list(SETS))
    p.add_argument("--langs", nargs="+", default=list(LANGS))
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=0, help="quick test on this many clips per set")
    p.add_argument("--ct2", action="store_true", help="the model is a compressed faster-whisper folder")
    p.add_argument("--device", default="cpu", help="for --ct2 only: cpu or cuda")
    return p


if __name__ == "__main__":
    main(parser().parse_args())
