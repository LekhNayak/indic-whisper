"""The compressed model must be able to write long Gujarati answers, right up to Whisper's limit."""
import subprocess
import sys
from pathlib import Path

import numpy as np

from compressed import load_compressed

END = 50257  # <|endoftext|>


def test_long_answers_are_not_cut_in_half(tmp_path):
    subprocess.run([sys.executable, Path(__file__).parents[1] / "scripts" / "export.py", "--model", "openai/whisper-tiny", "--out", tmp_path / "m"], check=True)
    model = load_compressed(str(tmp_path / "m"))
    sound = np.random.default_rng(0).normal(0, 0.05, 16000 * 5).astype(np.float32)
    # Forbidding the end token forces the model to write until it hits the limit.
    parts, _ = model.transcribe(sound, language="gu", beam_size=1, temperature=0.0, without_timestamps=True, suppress_tokens=[END],
                                compression_ratio_threshold=None, log_prob_threshold=None, no_speech_threshold=None)
    assert 440 <= max(len(p.tokens) for p in parts) <= 444
