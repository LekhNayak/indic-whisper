"""Checks that joining short clips loses no audio or text and never exceeds Whisper's limits."""
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from datasets import Dataset
from transformers import WhisperFeatureExtractor, WhisperTokenizerFast

import asr
from audio import RATE, to_flac
from train import GAP, Clips, join_clips

NAME = "openai/whisper-tiny"
WORDS = {"hi": "आज मौसम बहुत अच्छा है और हम बाहर जा रहे हैं".split(), "gu": "આજે હવામાન ખૂબ સારું છે અને અમે બહાર જઈએ છીએ".split()}


@pytest.fixture(scope="module")
def tok():
    return WhisperTokenizerFast.from_pretrained(NAME)


def clips(lang, n):
    rng = random.Random(0)
    seconds = [rng.uniform(1, 14) for _ in range(n)]
    return Dataset.from_dict(dict(duration=seconds, lang=[lang] * n, text=[" ".join(rng.choices(WORDS[lang], k=int(s * 2))) for s in seconds]))


def test_windows_use_every_clip_once_and_respect_the_limits(tok):
    parts = [clips("hi", 300), clips("gu", 300)]
    groups = join_clips(parts, tok, seed=1)
    assert sorted(x for g in groups for x in g) == [(p, i) for p in (0, 1) for i in range(300)]
    assert groups == join_clips(parts, tok, seed=1)  # a resumed run and the second GPU must build the same windows
    assert len(groups) < 450 and any(len(g) == 1 for g in groups)
    for g in groups:
        rows = [parts[p][i] for p, i in g]
        assert len({r["lang"] for r in rows}) == 1
        assert sum(r["duration"] for r in rows) + (len(g) - 1) * len(GAP) / RATE <= 30
        assert len(asr.label_ids(tok, " ".join(r["text"] for r in rows), rows[0]["lang"])) <= 448


def test_joined_window_holds_the_audio_and_text_of_all_its_clips(tok):
    extractor = WhisperFeatureExtractor.from_pretrained(NAME)
    waves = [np.sin(np.arange(RATE * s) * f).astype(np.float32) / 2 for s, f in ((2, 0.1), (3, 0.3))]
    part = Dataset.from_dict(dict(duration=[2.0, 3.0], lang=["hi", "hi"], text=["नमस्ते दुनिया", "आप कैसे हैं"], audio=[to_flac(w) for w in waves]))
    joined = Clips([part], extractor, tok, train=False, groups=[[(0, 0), (0, 1)]])[0]
    assert tok.decode(joined["labels"], skip_special_tokens=True) == "नमस्ते दुनिया आप कैसे हैं"
    expected = asr.features(extractor, np.concatenate([waves[0], GAP, waves[1]]))
    assert np.abs(joined["input_features"] - expected).max() < 0.05  # FLAC stores 16 bits, so a tiny difference is normal
    alone = Clips([part], extractor, tok, train=False)
    assert len(alone) == 2 and tok.decode(alone[1]["labels"], skip_special_tokens=True) == "आप कैसे हैं"


def test_two_gpus_do_not_keep_a_second_copy_of_the_gradients(tmp_path):
    """With --accum, a second copy (3 GB on Turbo) stayed in memory from step 1 on and Kaggle's GPUs ran out."""
    root = Path(__file__).parents[1]
    jobs = [subprocess.Popen([sys.executable, root / "tests/two_gpu_memory.py", tmp_path / "out"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                             env=os.environ | dict(RANK=str(r), LOCAL_RANK=str(r), WORLD_SIZE="2", MASTER_ADDR="127.0.0.1", MASTER_PORT="29541", USE_LIBUV="0",
                                                   OMP_NUM_THREADS="1", PYTHONIOENCODING="utf-8", PYTHONPATH=str(root / "scripts"))) for r in (0, 1)]
    for text in [j.communicate(timeout=300)[0] for j in jobs]:
        assert "BLOCKS" in text, text[-3000:]
        blocks = json.loads(text.split("BLOCKS ")[1].splitlines()[0].replace("(", "[").replace(")", "]"))
        assert len(blocks) == 3
        assert all(shared <= 3 < 20 < grads for shared, grads in blocks), blocks  # all gradients sit in a few shared buffers
