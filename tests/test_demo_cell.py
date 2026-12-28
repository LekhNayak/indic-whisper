"""The Kaggle demo cell: the sound, the correct text, the language and both results must always belong together."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
from datasets import Dataset

from audio import RATE, to_flac

SOURCE = (Path(__file__).parents[1] / "kaggle/interactive_test.py").read_text(encoding="utf-8")


def test_every_box_comes_from_the_same_recording(tmp_path, monkeypatch):
    clip = np.sin(np.arange(RATE * 2) * 0.1).astype(np.float32) / 2
    Dataset.from_dict(dict(audio=[to_flac(clip)], text=["नमस्ते"])).save_to_disk(tmp_path / "d")
    for lang in ("hi", "mr", "gu"):
        shutil.copy(next((tmp_path / "d").glob("*.arrow")), tmp_path / f"val_{lang}.arrow")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: None)
    before_models, after_models = SOURCE.split("trained = ")[0], SOURCE[SOURCE.index("def stuck(text)"):SOURCE.index("with gr.Blocks(")]
    cell = {"BEFORE": "before", "AFTER": "after"}
    exec(before_models + after_models.replace("/kaggle/input/**", tmp_path.as_posix()), cell)
    cell["write"] = lambda model, wav, lang: (f"{model} {lang} {len(wav)}", "1 s")

    rate, wav = cell["random_clip"]("Hindi")
    for boxes in cell["compare"]((rate, wav), "Marathi"):  # even if the menu says something else by now
        assert list(boxes[:2]) == ["Hindi, 2.0 seconds", "नमस्ते"]
    assert (boxes[2], boxes[4]) == (f"before hi {2 * RATE}", f"after hi {2 * RATE}")

    own = np.stack([np.repeat(wav, 3)] * 2, axis=1)  # a 48 kHz stereo microphone recording
    *_, boxes = cell["compare"]((3 * RATE, own), "Marathi")
    assert boxes[0] == "Marathi, 2.0 seconds" and "own audio" in boxes[1] and boxes[4] == f"after mr {2 * RATE}"
    assert cell["new_language"]((rate, wav))[0] is None and cell["new_language"]((3 * RATE, own))[0] is not None

    pieces = cell["split"](np.concatenate([clip] * 20), 12 * RATE)
    assert sum(map(len, pieces)) == 40 * RATE and max(map(len, pieces)) <= 12 * RATE
