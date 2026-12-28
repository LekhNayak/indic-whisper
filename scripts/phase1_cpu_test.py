"""Time Whisper-Small-sized training steps on this CPU without loading the full model.

Builds random-weight models with 1, 2 and 3 of Small's 12 encoder/decoder layers, times
forward+backward on one 30 s clip, and fits a line to project the 12-layer cost.
Random weights are fine here: speed does not depend on the weight values.
shortcut: tiny vocabulary and no optimizer step, so the projection is slightly optimistic for this PC.
"""
import ctypes, gc, json, statistics, sys, time

MIN_FREE_GB = 0.45  # stop before Windows runs out of virtual memory and other apps crash


def free_commit_gb():
    class M(ctypes.Structure):
        _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (k, ctypes.c_ulonglong) for k in ("tp", "ap", "tc", "ac", "tv", "av", "ax")]
    m = M(); m.n = ctypes.sizeof(M)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ac / 2**30


def guard(stage):
    free = free_commit_gb()
    print(f"[{stage}] free virtual memory {free:.2f} GB", flush=True)
    if free < MIN_FREE_GB:
        sys.exit(f"STOPPED at '{stage}': below {MIN_FREE_GB} GB, not safe to continue")


def on_mains():
    buf = (ctypes.c_ubyte * 12)()
    ctypes.windll.kernel32.GetSystemPowerStatus(buf)
    return {0: False, 1: True}.get(buf[0])


guard("start")
import torch
from transformers import WhisperConfig, WhisperForConditionalGeneration
guard("after imports")

SMALL = dict(d_model=768, encoder_attention_heads=12, decoder_attention_heads=12,
             encoder_ffn_dim=3072, decoder_ffn_dim=3072, num_mel_bins=80)


def build(layers, vocab):
    ids = dict(pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=1)
    return WhisperForConditionalGeneration(WhisperConfig(
        **SMALL, **ids, vocab_size=vocab, encoder_layers=layers, decoder_layers=layers))


# Meta device: counts parameters without allocating them.
with torch.device("meta"):
    n_params = sum(p.numel() for p in build(12, 51865).model.parameters())

torch.manual_seed(0)
audio, labels = torch.randn(1, 80, 3000), torch.randint(3, 1000, (1, 128))
times = {}
for layers in (1, 2, 3):
    guard(f"before {layers} layer(s)")
    model = build(layers, 1000).train()
    runs = []
    for i in range(4):
        t = time.perf_counter()
        model(input_features=audio, labels=labels).loss.backward()
        model.zero_grad(set_to_none=True)
        if i:  # the first run is warm-up
            runs.append(time.perf_counter() - t)
    times[layers] = statistics.median(runs)
    print(f"  {layers} layer(s): median {times[layers]:.2f} s, runs {[round(r, 2) for r in runs]}", flush=True)
    del model; gc.collect()  # the model has reference cycles, so del alone keeps it in RAM

fit = statistics.linear_regression(list(times), list(times.values()))
r = statistics.correlation(list(times), list(times.values()))
per_clip = fit.intercept + 12 * fit.slope
out = dict(torch=torch.__version__, threads=torch.get_num_threads(), plugged_in=on_mains(),
           small_params_millions=round(n_params / 1e6, 1),
           train_memory_gb_weights_grads_adam_fp32=round(n_params * 16 / 2**30, 1),
           measured_seconds_per_step={k: round(v, 3) for k, v in times.items()},
           linear_fit_r=round(r, 4),
           projected_seconds_per_clip_small=round(per_clip, 1),
           projected_hours_per_1000_clips=round(per_clip * 1000 / 3600, 1))
print(json.dumps(out, indent=2))
