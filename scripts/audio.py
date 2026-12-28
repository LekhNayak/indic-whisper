"""Audio and clip-file helpers shared by every script."""
import io
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

RATE = 16000
# Longest piece of audio given to Whisper at once. It hears 30 s but writes at most 448 tokens, and Gujarati
# needs about 30 tokens per second (Hindi and Marathi about 12), so longer Gujarati audio would be cut off.
MAX_SECONDS = {"hi": 30, "mr": 30, "gu": 12}


def to_16k_mono(raw):
    """Any audio file's bytes -> float32 array at 16 kHz. Raises if the file is broken."""
    try:
        wav, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
        if rate == RATE:
            return wav
    except sf.LibsndfileError:
        pass  # m4a and similar: ffmpeg below can read them
    with tempfile.TemporaryDirectory() as tmp:  # a real file, because m4a cannot be read from a pipe
        path = Path(tmp) / "clip"
        path.write_bytes(raw)
        pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"],
                             capture_output=True, check=True).stdout
    return np.frombuffer(pcm, dtype=np.float32)


def to_flac(wav):
    buf = io.BytesIO()
    sf.write(buf, np.clip(wav, -1, 1), RATE, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def from_flac(raw):
    return sf.read(io.BytesIO(raw), dtype="float32")[0]


def split(wav, lang):
    """Cut audio that is too long at the quietest moment near its middle, until every piece fits."""
    if len(wav) <= MAX_SECONDS[lang] * RATE:
        return [wav]
    step = RATE // 10
    lo, hi = int(len(wav) * 0.3), int(len(wav) * 0.7)
    cut = min(range(lo, hi - step, step // 2), key=lambda i: float(np.square(wav[i:i + step]).sum())) + step // 2
    return split(wav[:cut], lang) + split(wav[cut:], lang)


def open_clips(path):
    """Memory-mapped, so a 2 GB file does not fill the RAM."""
    from datasets import Dataset
    return Dataset.from_file(str(path))
