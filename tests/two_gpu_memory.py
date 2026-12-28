"""Run by test_train.py in two processes: trains a tiny model with the real script and reports where the gradients live."""
import sys

import numpy as np
import torch
from datasets import Dataset
from transformers import WhisperConfig, WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizerFast

import train
from audio import RATE, to_flac

NAME = "openai/whisper-tiny"
torch.manual_seed(0)
config = WhisperConfig(d_model=16, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=16, decoder_ffn_dim=16)
model, blocks = WhisperForConditionalGeneration(config), []


def look(*_):
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if model.training and grads:  # the second half of a step: the first half's gradients are still in memory
        blocks.append((len({g.untyped_storage()._cdata for g in grads}), len(grads)))


model.register_forward_pre_hook(look)
clip = to_flac(np.sin(np.arange(RATE) * 0.1).astype(np.float32) / 2)
train.asr.load = lambda path: (model, WhisperFeatureExtractor.from_pretrained(NAME), WhisperTokenizerFast.from_pretrained(NAME))
train.open_clips = lambda path: Dataset.from_dict(dict(duration=[1.0] * 16, lang=["hi"] * 16, text=["नमस्ते"] * 16, audio=[clip] * 16))
train.asr.transcribe = lambda model, tok, feats, langs: torch.full((len(langs), 4), tok.eos_token_id)
train.main(train.parser().parse_args(["--langs", "hi", "--batch", "1", "--accum", "2", "--max-steps", "3", "--skip-first-eval", "--workers", "0", "--out", sys.argv[1]]))
print("BLOCKS", blocks, flush=True)
