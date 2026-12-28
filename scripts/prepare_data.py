"""Build the fixed test sets, the validation set and the training clips for one language.

    python scripts/prepare_data.py --lang hi --out data --hours 40

No GPU needed. Shards are downloaded one at a time and deleted after use, so the full datasets are never stored.
Held-out sets are chosen first. Training then refuses any clip that shares a speaker or a sentence with them.
"""
import argparse
import collections
import csv
import hashlib
import json
import random
import re
import shutil
import tempfile
import unicodedata
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from audio import RATE, open_clips, to_16k_mono, to_flac
from normalize import normalize

NAMES = {"hi": "hindi", "mr": "marathi", "gu": "gujarati"}
SCRIPTS = {"hi": (0x0900, 0x097F), "mr": (0x0900, 0x097F), "gu": (0x0A80, 0x0AFF)}
IV, KB, FL = "ai4bharat/IndicVoices", "ai4bharat/Kathbath", "google/fleurs"
MIN_S, MAX_S, MAX_LABELS = 1.0, 30.0, 448
MAX_SHARDS = 16          # per source: a subset, never the whole dataset
SPEAKER_MINUTES = {IV: 20, KB: 60}  # stops one voice dominating; Kathbath has far fewer speakers
SCHEMA = pa.schema([("id", pa.string()), ("source", pa.string()), ("lang", pa.string()), ("speaker", pa.string()),
                    ("cluster", pa.string()), ("scenario", pa.string()), ("gender", pa.string()),
                    ("duration", pa.float64()), ("text", pa.string()), ("audio", pa.binary())])


def list_files(repo, prefix):
    from huggingface_hub import HfApi
    return sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.startswith(prefix))


def fetch(repo, name, folder):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, name, repo_type="dataset", local_dir=folder)


class Shard:
    """One downloaded parquet file: read the cheap columns first, then audio only for the chosen rows."""

    def __init__(self, repo, name):
        self.repo, self.name = repo, name

    def __enter__(self):
        self.tmp = tempfile.mkdtemp()
        self.file = pq.ParquetFile(fetch(self.repo, self.name, self.tmp))
        self.audio = "audio_filepath" if "audio_filepath" in self.file.schema_arrow.names else "audio"
        return self

    def __exit__(self, *_):
        self.file.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def rows(self):
        cols = [c for c in self.file.schema_arrow.names if c != self.audio]
        return [dict(r, _i=i) for i, r in enumerate(self.file.read(columns=cols).to_pylist())]

    def with_audio(self, rows):
        want, start = {r["_i"]: r for r in rows}, 0
        for g in range(self.file.num_row_groups):
            size = self.file.metadata.row_group(g).num_rows
            picked = [i for i in range(start, start + size) if i in want]
            if picked:
                col = self.file.read_row_group(g, columns=[self.audio]).column(0)
                for i in picked:
                    yield want[i], col[i - start].as_py()["bytes"]
            start += size


def clean(text):
    """NFC, transcriber tags such as [noise] or <laugh> removed, spaces tidied."""
    return " ".join(re.sub(r"\[[^\]]*\]|<[^>]*>", " ", unicodedata.normalize("NFC", text or "")).split())


def text_problem(text, seconds, lang, count_tokens):
    letters = [c for c in text if unicodedata.category(c)[0] in "LM"]
    lo, hi = SCRIPTS[lang]
    if not letters or not normalize(text, lang):
        return "empty_text"
    if sum(lo <= ord(c) <= hi for c in letters) < 0.98 * len(letters):
        return "wrong_script"
    if not MIN_S <= seconds <= MAX_S:
        return "too_short" if seconds < MIN_S else "too_long"
    if not 1 <= len(letters) / seconds <= 35:  # far outside human speaking speed: transcript does not match
        return "text_audio_mismatch"
    if count_tokens(text) > MAX_LABELS:
        return "over_448_tokens"


def rank(value):
    """A fixed pseudo-random order that never depends on run order."""
    return hashlib.sha1(str(value).encode()).hexdigest()


def pick_held_out(rows, quotas, used_sentences, per_speaker, lang):
    """Give whole speakers to each set in turn, so no speaker is ever in two sets."""
    speakers = collections.defaultdict(list)
    for r in rows:
        speakers[r["speaker"]].append(r)
    order = iter(sorted(speakers, key=rank))
    out = {name: [] for name in quotas}
    for name, quota in quotas.items():
        while len(out[name]) < quota:
            speaker = next(order, None)
            if speaker is None:
                break
            taken = 0
            for r in sorted(speakers[speaker], key=lambda r: rank(r["id"])):
                sentence = normalize(r["text"], lang)
                if taken < per_speaker and len(out[name]) < quota and sentence not in used_sentences:
                    used_sentences.add(sentence)
                    out[name].append(r)
                    taken += 1
    return out


class Writer:
    def __init__(self, path):
        self.sink = pa.ipc.new_stream(str(path), SCHEMA)
        self.batch, self.seconds, self.clips, self.log = [], 0.0, 0, []

    def add(self, row, flac):
        self.batch.append({k: row.get(k) for k in SCHEMA.names if k != "audio"} | {"audio": flac})
        self.log.append((row["id"], row["speaker"], row["text"], row["scenario"], row["duration"], hashlib.sha1(flac).hexdigest()))
        self.seconds += row["duration"]
        self.clips += 1
        if len(self.batch) == 100:
            self.flush()

    def flush(self):
        if self.batch:
            self.sink.write_batch(pa.RecordBatch.from_pylist(self.batch, SCHEMA))
        self.batch = []

    def close(self):
        self.flush()
        self.sink.close()

    def summary(self):
        by = collections.Counter()
        for x in self.log:
            by[x[3]] += x[4] / 3600
        return dict(clips=self.clips, hours=round(self.seconds / 3600, 2), speakers=len({x[1] for x in self.log if x[1]}),
                    hours_by_type={k: round(v, 2) for k, v in by.items()})


def decode(raw, row, dropped):
    """FLAC bytes with the true duration stored on the row, or None if the clip is unusable."""
    try:
        wav = to_16k_mono(raw)
    except Exception:
        dropped["corrupt_audio"] += 1
        return None
    row["duration"] = len(wav) / RATE
    if not len(wav) or abs(wav).max() < 1e-3:
        dropped["silent_audio"] += 1
        return None
    return to_flac(wav)


def usable(shard, source, lang, count_tokens, dropped):
    tag = "indicvoices" if source == IV else "kathbath"
    for r in shard.rows():
        text = clean(r["text"])
        problem = text_problem(text, r["duration"] or 0, lang, count_tokens)
        if r.get("speaker_id") in (None, ""):
            problem = "missing_speaker_id"  # cannot prove it is not also in the test set
        if problem:
            dropped[problem] += 1
            continue
        speaker = f"{tag}_{r['speaker_id']}"
        yield dict(_i=r["_i"], id=f"{tag}/{shard.name}#{r['_i']}", source=tag, lang=lang, speaker=speaker, cluster=speaker,
                   scenario=f"{tag}:{r.get('scenario') or 'unspecified'}", gender=str(r.get("gender") or ""),
                   duration=r["duration"], text=text)


def build(lang, out, hours, test_clips, val_clips, seed, count_tokens):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    name, dropped, stats, writers = NAMES[lang], collections.Counter(), {}, {}

    def writer(split):
        writers[split] = Writer(out / f"{split}_{lang}.arrow")
        return writers[split]

    # 1. FLEURS test split: every clip, exactly as published.
    sentences, w = set(), writer("test_fleurs")
    for f in [f for f in list_files(FL, f"parquet-data/{lang}_in/") if "test" in Path(f).name]:
        with Shard(FL, f) as shard:
            for r, raw in shard.with_audio(shard.rows()):
                wav = to_16k_mono(raw)
                row = dict(id=f"fleurs/{lang}/{r['id']}/{r['_i']}", source="fleurs", lang=lang, speaker="",  # FLEURS publishes no speaker IDs
                           cluster=f"sentence_{r['id']}", scenario="fleurs:read", gender=str(r["gender"]),
                           duration=len(wav) / RATE, text=clean(r["raw_transcription"]))
                sentences.add(normalize(row["text"], lang))
                w.add(row, to_flac(wav))
    w.close()

    # 2. IndicVoices test + validation, and Kathbath validation, from the official "valid" splits.
    held_speakers = set()
    # Kathbath has few speakers, so take more clips from each: every held-out speaker is lost for training.
    for source, quotas, per_speaker in ((IV, {"test_indicvoices": test_clips, "val": val_clips // 2}, 5), (KB, {"val": val_clips // 2}, 25)):
        for f in list_files(source, f"{name}/valid-")[:1]:
            with Shard(source, f) as shard:
                picked = pick_held_out(list(usable(shard, source, lang, count_tokens, collections.Counter())), quotas, sentences, per_speaker, lang)
                where = {r["_i"]: split for split, rows in picked.items() for r in rows}
                for r, raw in shard.with_audio([r for rows in picked.values() for r in rows]):
                    held_speakers.add(r["speaker"])
                    if flac := decode(raw, r, dropped):
                        (writers.get(where[r["_i"]]) or writer(where[r["_i"]])).add(r, flac)
    writers["val"].close()
    writers["test_indicvoices"].close()

    # 3. Training clips: up to half Kathbath (mostly prepared speech), the rest IndicVoices (natural speech).
    w, rng = writer("train"), random.Random(seed)
    for source, goal in ((KB, hours * 1800), (IV, None)):
        goal = goal or hours * 3600 - w.seconds  # IndicVoices also fills whatever Kathbath could not provide
        shards = list_files(source, f"{name}/train-")
        rng.shuffle(shards)
        shards = shards[:MAX_SHARDS]
        got, per_speaker = 0.0, collections.Counter()
        share = goal / max(1, len(shards) * 0.6)  # spread over many shards for more voices
        for f in shards:
            if got >= goal:
                break
            with Shard(source, f) as shard:
                rows = list(usable(shard, source, lang, count_tokens, dropped))
                rng.shuffle(rows)
                chosen, taken = [], 0.0
                for r in rows:
                    if r["speaker"] in held_speakers:
                        dropped["held_out_speaker"] += 1
                    elif normalize(r["text"], lang) in sentences:
                        dropped["held_out_sentence"] += 1
                    elif taken < min(share, goal - got) and per_speaker[r["speaker"]] < SPEAKER_MINUTES[source] * 60:
                        chosen.append(r)
                        taken += r["duration"]
                        per_speaker[r["speaker"]] += r["duration"]
                for r, raw in shard.with_audio(chosen):
                    if flac := decode(raw, r, dropped):
                        w.add(r, flac)
                        got += r["duration"]
            print(f"[{lang}] {source.split('/')[1]}: {got / 3600:.1f} of {goal / 3600:.1f} h", flush=True)
    w.close()

    check(writers, sentences, held_speakers, lang)
    stats = dict(lang=lang, sets={k: v.summary() for k, v in writers.items()}, dropped_from_training=dict(dropped),
                 seed=seed, note="FLEURS has no speaker IDs, so speaker overlap with it cannot be checked.")
    (out / f"stats_{lang}.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(out / f"held_out_ids_{lang}.csv", "w", newline="", encoding="utf-8-sig") as f:
        c = csv.writer(f)
        c.writerow(["set", "id", "speaker", "text", "audio_sha1"])
        for split in ("test_fleurs", "test_indicvoices", "val"):
            c.writerows([split, x[0], x[1], x[2], x[5]] for x in writers[split].log)
    listen = out / "listen"
    listen.mkdir(exist_ok=True)
    clips = open_clips(out / f"train_{lang}.arrow")
    with open(listen / f"{lang}.txt", "w", encoding="utf-8") as f:
        for n, i in enumerate(rng.sample(range(len(clips)), min(5, len(clips))), 1):
            (listen / f"{lang}_{n}.flac").write_bytes(clips[i]["audio"])
            f.write(f"{lang}_{n}.flac [{clips[i]['scenario']}] {clips[i]['text']}\n")
    return stats


def check(writers, sentences, held_speakers, lang):
    """Fail loudly if anything held out reached the training set."""
    test, val = writers["test_indicvoices"].log, writers["val"].log
    assert test and val and writers["train"].log and writers["test_fleurs"].log, "a set is empty"
    assert not {x[1] for x in test} & {x[1] for x in val}, "a speaker is in both test and validation"
    for x in writers["train"].log:
        assert x[1] not in held_speakers, f"held-out speaker in training: {x[0]}"
        assert normalize(x[2], lang) not in sentences, f"held-out sentence in training: {x[0]}"
    held_audio = {x[5] for k, w in writers.items() if k != "train" for x in w.log}
    assert not held_audio & {x[5] for x in writers["train"].log}, "a held-out recording is in training"


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--lang", required=True, choices=NAMES)
    p.add_argument("--out", default="data")
    p.add_argument("--hours", type=float, default=40)
    p.add_argument("--test-clips", type=int, default=300)
    p.add_argument("--val-clips", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    return p


if __name__ == "__main__":
    a = parser().parse_args()
    from transformers import WhisperTokenizerFast
    tok = WhisperTokenizerFast.from_pretrained("openai/whisper-small")
    s = build(a.lang, a.out, a.hours, a.test_clips, a.val_clips, a.seed, lambda t: len(tok(t, add_special_tokens=False).input_ids) + 4)
    print(json.dumps(s, indent=2, ensure_ascii=False))
