"""Whisper helpers shared by training and evaluation, so "before" and "after" are always decoded the same way."""
import re
import unicodedata

import torch
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizerFast

from audio import RATE
from normalize import RETRIES, is_stuck


def load(path, dtype=torch.float32, device="cpu"):
    model = WhisperForConditionalGeneration.from_pretrained(path, dtype=dtype).to(device)
    # Older checkpoints carry a fixed language. Clear it: the language always comes from the clip.
    model.config.forced_decoder_ids = None
    for key in ("forced_decoder_ids", "language", "task"):
        setattr(model.generation_config, key, None)
    return model, WhisperFeatureExtractor.from_pretrained(path), WhisperTokenizerFast.from_pretrained(path)


def features(extractor, wav):
    return extractor(wav, sampling_rate=RATE).input_features[0]


def writable(text):
    """Remove brackets, quotes, colons and similar symbols from training text.

    Whisper is never allowed to output them. A model trained to write one gets stuck at that point and invents words.
    """
    text = "".join(c if unicodedata.category(c)[0] not in "PS" or c in ",.?!।%-'" else " " for c in text)
    return " ".join(re.sub(r"(?<!\S)[-']+|[-']+(?!\S)", " ", text).split())


def label_ids(tok, text, lang):
    """<|hi|><|transcribe|><|notimestamps|> text <|endoftext|>.

    The start token is left out because Whisper adds it itself when it shifts the labels.
    """
    prefix = tok.convert_tokens_to_ids([f"<|{lang}|>", "<|transcribe|>", "<|notimestamps|>"])
    return prefix + tok(writable(text), add_special_tokens=False).input_ids + [tok.eos_token_id]


@torch.no_grad()
def transcribe(model, tok, feats, langs):
    """Most likely text first. Clips that got stuck in a loop are tried again with more and more randomness.

    This is Whisper's standard procedure, with a loop check that also works for Indian languages. Without it the
    original model looks far worse than it is, and the improvement would be exaggerated.
    """
    def run(rows, **how):
        return model.generate(input_features=feats[rows], language=[langs[i] for i in rows], task="transcribe",
                              return_timestamps=False, num_beams=1, **how)

    stuck = lambda x: is_stuck(tok.decode(x, skip_special_tokens=True))
    ids = list(run(list(range(len(langs))), do_sample=False))
    again = [i for i, x in enumerate(ids) if stuck(x)]
    for temperature in RETRIES:
        if not again:
            break
        for i, new in zip(list(again), run(again, do_sample=True, temperature=temperature)):
            if not stuck(new):  # if nothing ever helps, the first and most likely answer stays
                ids[i] = new
                again.remove(i)
    return torch.nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=tok.pad_token_id)
