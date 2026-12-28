"""Make a small, fast version of a Whisper model for a normal PC (CTranslate2, 8-bit).

    python scripts/export.py --model runs/train/best --out models/after
"""
import argparse
import tempfile
from pathlib import Path

from ctranslate2.converters import TransformersConverter

import asr

def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    return p


if __name__ == "__main__":
    a = parser().parse_args()
    with tempfile.TemporaryDirectory() as tmp:  # re-save first, so "before" and "after" have the same files and settings
        model, extractor, tok = asr.load(a.model)
        for part in (model, extractor, tok):
            part.save_pretrained(tmp)
        TransformersConverter(tmp, copy_files=["tokenizer.json", "preprocessor_config.json"]).convert(a.out, quantization="int8", force=True)
    size = sum(f.stat().st_size for f in Path(a.out).iterdir()) / 2**20
    print(f"Saved {a.out} ({size:.0f} MB)")
