"""Fine-tune Whisper on the clips made by prepare_data.py.

One GPU:   python scripts/train.py --model openai/whisper-small --lr 1e-5 --max-steps 300
Two GPUs:  accelerate launch --multi_gpu --num_processes 2 scripts/train.py ...
Bug check: python scripts/train.py --overfit 20 --max-steps 150 --lr 1e-4
Next round: pass the previous round's folder or Hugging Face repo as --model.
"""
import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path

START = time.time()  # the time limit counts from here

import numpy as np
import torch
import transformers
from scipy.signal import resample_poly
from transformers import EarlyStoppingCallback, Seq2SeqTrainer, Seq2SeqTrainingArguments, TrainerCallback, set_seed

import asr
from audio import RATE, from_flac, open_clips
from normalize import LANGS, error_counts, normalize

SPEEDS = ((10, 11), (20, 21), (20, 19), (10, 9))  # 1.10x, 1.05x, 0.95x, 0.90x
GAP = np.zeros(int(0.3 * RATE), np.float32)  # pause between joined clips


def augment(wav, rng):
    """Light changes, training clips only: 30% get a new speed, 30% get background noise."""
    if rng.random() < 0.3:
        up, down = SPEEDS[rng.integers(len(SPEEDS))]
        if len(wav) * up / down <= 30 * RATE:
            wav = resample_poly(wav, up, down).astype(np.float32)
    if rng.random() < 0.3:
        spectrum = np.fft.rfft(rng.standard_normal(len(wav)))
        noise = np.fft.irfft(spectrum / np.sqrt(np.arange(len(spectrum)) + 1), len(wav))  # pink noise, like a room or fan
        snr = 10 ** (rng.uniform(10, 30) / 20)
        wav = wav + (noise * wav.std() / (noise.std() * snr + 1e-9)).astype(np.float32)
    return wav


def join_clips(parts, tok, seed):
    """Put several short clips of one language into one window.

    Whisper always processes 30 seconds, so a lone 6-second clip wastes most of the work. Every window gets a random
    length limit, so the model still sees short, medium and long audio. Text never exceeds Whisper's 448 tokens.
    """
    rng, groups = np.random.default_rng(seed), []
    for p, part in enumerate(parts):
        seconds, texts, langs = list(part["duration"]), list(part["text"]), list(part["lang"])
        room = space = 0
        for i in rng.permutation(len(part)).tolist():
            tokens, needed = len(asr.label_ids(tok, texts[i], langs[i])), seconds[i] + len(GAP) / RATE
            if needed <= room and tokens <= space:
                groups[-1].append((p, i))
            else:
                groups.append([(p, i)])
                room, space = rng.uniform(5, 29), 448
            room, space = room - needed, space - tokens
    return groups


class Clips(torch.utils.data.Dataset):
    def __init__(self, parts, extractor, tok, train, groups=None):
        self.parts, self.extractor, self.tok, self.train = parts, extractor, tok, train
        self.groups = groups or [[(p, i)] for p, part in enumerate(parts) for i in range(len(part))]

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, n):
        rows = [self.parts[p][i] for p, i in self.groups[n]]
        wav = np.concatenate([x for r in rows for x in (GAP, from_flac(r["audio"]))][1:])
        if self.train:
            wav = augment(wav, np.random.default_rng(torch.randint(2**31, (1,)).item()))
        return dict(input_features=asr.features(self.extractor, wav),
                    labels=asr.label_ids(self.tok, " ".join(r["text"] for r in rows), rows[0]["lang"]))


def collate(batch):
    longest = max(len(b["labels"]) for b in batch)
    return dict(input_features=torch.from_numpy(np.stack([b["input_features"] for b in batch])),
                labels=torch.tensor([b["labels"] + [-100] * (longest - len(b["labels"])) for b in batch]))


def take_hours(clips, hours, seed):
    """A fixed random subset, so the pilot set is always the same clips."""
    order = np.random.default_rng(seed).permutation(len(clips))
    if hours:
        order = order[np.cumsum(np.array(clips["duration"])[order]) <= hours * 3600]
    return clips.select(order.tolist())


class Trainer(Seq2SeqTrainer):
    """Validation uses real transcription, with the language read from each clip's own label."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Whisper's forward() takes extra arguments but ignores the token count the Trainer sends. Left on, the
        # Trainer would double the loss on two GPUs and skip averaging when gradients are accumulated.
        self.model_accepts_loss_kwargs = False
        # Two GPUs: keep the gradients inside the buffer the GPUs exchange them through, not in a second copy (3 GB on
        # Turbo). With --accum this only works together with sync_each_batch below.
        self.accelerator.ddp_handler.gradient_as_bucket_view = True

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None, **_):
        inputs = self._prepare_inputs(inputs)
        model = self.accelerator.unwrap_model(model)
        langs = [t.strip("<|>") for t in self.processing_class.convert_ids_to_tokens(inputs["labels"][:, 0].tolist())]
        with torch.no_grad(), self.compute_loss_context_manager():
            loss = model(**inputs).loss
            ids = asr.transcribe(model, self.processing_class, inputs["input_features"], langs)
        pad = self.processing_class.pad_token_id
        return loss, torch.nn.functional.pad(ids, (0, 512 - ids.shape[1]), value=pad), \
            torch.nn.functional.pad(inputs["labels"], (0, 512 - inputs["labels"].shape[1]), value=-100)


def make_metrics(tok):
    def metrics(pred):
        out = {}
        labels = np.where(pred.label_ids < 0, tok.pad_token_id, pred.label_ids)
        guesses = np.where(pred.predictions < 0, tok.pad_token_id, pred.predictions)
        langs = np.array([t.strip("<|>") for t in tok.convert_ids_to_tokens(labels[:, 0].tolist())])
        for lang in [x for x in LANGS if x in langs]:
            refs = tok.batch_decode(labels[langs == lang], skip_special_tokens=True)
            hyps = tok.batch_decode(guesses[langs == lang], skip_special_tokens=True)
            e = [error_counts(normalize(r, lang), normalize(h, lang)) for r, h in zip(refs, hyps)]
            out[f"wer_{lang}"] = 100 * sum(x["word_errors"] for x in e) / sum(x["ref_words"] for x in e)
            out[f"cer_{lang}"] = 100 * sum(x["char_errors"] for x in e) / sum(x["ref_chars"] for x in e)
        out["wer_avg"] = float(np.mean([v for k, v in out.items() if k.startswith("wer_")]))
        return out
    return metrics


class Keeper(TrainerCallback):
    """Measures speed, stops before the session limit, keeps the best model and backs everything up."""

    def __init__(self, out, time_limit_h, hub, extractor, tok):
        self.out, self.limit, self.hub, self.extractor, self.tok = Path(out), time_limit_h * 3600, hub, extractor, tok
        self.last, self.step_seconds = None, []
        saved = self.out / "best" / "metrics.json"
        self.best = json.loads(saved.read_text())["wer_avg"] if saved.exists() else math.inf

    def on_step_end(self, args, state, control, **_):
        now = time.time()
        if self.last:
            self.step_seconds.append(now - self.last)
        self.last = now
        if state.global_step % 5 == 0:
            late = torch.tensor(float(now - START > self.limit), device=args.device)
            if torch.distributed.is_initialized():  # both GPUs must agree, or one would wait forever
                torch.distributed.all_reduce(late, op=torch.distributed.ReduceOp.MAX)
            if late:
                print("Time limit reached: saving and stopping cleanly.", flush=True)
                control.should_evaluate = control.should_save = control.should_training_stop = True

    def on_evaluate(self, args, state, control, metrics, model, **_):
        self.last = None
        wer = metrics.get("eval_wer_avg", math.inf)
        if state.is_world_process_zero and state.global_step and wer < self.best:
            self.best, best = wer, self.out / "best"
            model.save_pretrained(best)
            self.extractor.save_pretrained(best)
            self.tok.save_pretrained(best)
            (best / "metrics.json").write_text(json.dumps({"step": state.global_step} | {k.removeprefix("eval_"): v for k, v in metrics.items()}, indent=2))
            self.upload(best, "best")

    def on_save(self, args, state, control, **_):
        self.last = None
        if state.is_world_process_zero:
            self.upload(self.out / f"checkpoint-{state.global_step}", "last-checkpoint")

    def upload(self, folder, name):
        if not self.hub:
            return
        from huggingface_hub import HfApi
        try:
            HfApi().upload_folder(repo_id=self.hub, folder_path=folder, path_in_repo=name, delete_patterns=["*"])
            HfApi().super_squash_history(self.hub)  # old checkpoints would otherwise fill the free private storage
        except Exception as e:  # a network problem must not kill hours of training
            print(f"WARNING: backup of {name} failed: {e}", flush=True)


def main(a):
    set_seed(a.seed)
    out, main_process = Path(a.out), int(os.environ.get("RANK", 0)) == 0
    resume = None
    if a.hub:
        from huggingface_hub import HfApi, snapshot_download
        if main_process:
            HfApi().create_repo(a.hub, private=True, exist_ok=True)
    if a.resume:
        if a.hub:
            snapshot_download(a.hub, local_dir=out / "hub", allow_patterns=["last-checkpoint/*", "best/*"])
            resume = out / "hub" / "last-checkpoint"
            if main_process and (out / "hub" / "best").exists():
                shutil.copytree(out / "hub" / "best", out / "best", dirs_exist_ok=True)
        else:
            resume = max(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]), default=None)
        if not resume or not (resume / "trainer_state.json").exists():
            raise SystemExit("Nothing to resume from: no saved checkpoint was found.")

    model, extractor, tok = asr.load(a.model)
    model.config.apply_spec_augment = not a.overfit  # hides random time and pitch bands, training only
    model.config.mask_time_prob, model.config.mask_feature_prob = 0.05, 0.05
    if a.lora_r:
        from peft import LoraConfig, get_peft_model
        model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05,
                                                 target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]))

    data = Path(a.data)
    train = [take_hours(open_clips(data / f"train_{l}.arrow"), a.hours, a.seed) for l in a.langs]
    val = [open_clips(data / f"val_{l}.arrow") for l in a.langs]
    if a.overfit:
        train = val = [t.select(range(math.ceil(a.overfit / len(train)))) for t in train]
    train_set = Clips(train, extractor, tok, train=not a.overfit, groups=join_clips(train, tok, a.seed) if a.join else None)
    val_set = Clips(val, extractor, tok, train=False)  # never joined: validation stays exactly the same

    gpu, world = torch.cuda.is_available(), int(os.environ.get("WORLD_SIZE", 1))
    total = a.max_steps if a.max_steps > 0 else math.ceil(len(train_set) / (a.batch * world * a.accum)) * a.epochs
    every = min(a.eval_steps, total)
    args = Seq2SeqTrainingArguments(
        output_dir=str(out), max_steps=total, learning_rate=a.lr, warmup_steps=max(1, int(0.1 * total)), lr_scheduler_type="linear",
        per_device_train_batch_size=a.batch, per_device_eval_batch_size=max(8, a.batch), gradient_accumulation_steps=a.accum,
        fp16=gpu, use_cpu=not gpu, gradient_checkpointing=not a.no_grad_ckpt, gradient_checkpointing_kwargs={"use_reentrant": False},
        optim=a.optim, weight_decay=0.0 if a.overfit else 0.01, seed=a.seed, data_seed=a.seed,
        eval_strategy="steps", eval_steps=every, eval_on_start=not (a.resume or a.skip_first_eval), save_strategy="steps", save_steps=every, save_total_limit=1,
        metric_for_best_model="wer_avg", greater_is_better=False, predict_with_generate=True,
        logging_steps=max(1, min(25, total // 10)), report_to="none", dataloader_num_workers=a.workers,
        remove_unused_columns=False, label_names=["labels"], ddp_find_unused_parameters=False,
        accelerator_config={"gradient_accumulation_kwargs": {"sync_each_batch": True}},
        ddp_backend="gloo" if world > 1 and not gpu else None)
    keeper = Keeper(out, a.time_limit_h, a.hub, extractor, tok)
    trainer = Trainer(model=model, args=args, train_dataset=train_set, eval_dataset=val_set, data_collator=collate,
                      processing_class=tok, compute_metrics=make_metrics(tok),
                      callbacks=[keeper, EarlyStoppingCallback(early_stopping_patience=a.patience)])
    if main_process:
        print(f"{sum(map(len, train))} training clips in {len(train_set)} windows, {len(val_set)} validation clips, {total} steps, {world} process(es)", flush=True)
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    if not trainer.is_world_process_zero():
        return

    best = out / "best"
    if a.lora_r and (best / "adapter_config.json").exists():  # merge LoRA into a normal Whisper model
        from peft import PeftModel
        merged = PeftModel.from_pretrained(asr.load(a.model)[0], best).merge_and_unload()
        notes = (best / "metrics.json").read_text()
        shutil.rmtree(best)
        merged.save_pretrained(best)
        extractor.save_pretrained(best)
        tok.save_pretrained(best)
        (best / "metrics.json").write_text(notes)
        keeper.upload(best, "best")

    history = trainer.state.log_history
    steps = keeper.step_seconds[2:] or keeper.step_seconds  # the first steps include start-up time
    summary = dict(settings=vars(a), steps_done=trainer.state.global_step, steps_planned=total, resumed_from=str(resume) if resume else None,
                   train_clips=sum(map(len, train)), train_windows=len(train_set), clips_per_step=a.batch * world * a.accum, processes=world,
                   seconds_per_step=round(float(np.median(steps)), 3) if steps else None,
                   peak_gpu_memory_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if gpu else None,
                   hours_total=round((time.time() - START) / 3600, 3),
                   validation=[{k.removeprefix("eval_"): v for k, v in h.items()} for h in history if "eval_wer_avg" in h],
                   train_loss=[[h["step"], h["loss"]] for h in history if "loss" in h],
                   best=json.loads((best / "metrics.json").read_text()) if (best / "metrics.json").exists() else None,
                   versions=dict(torch=torch.__version__, transformers=transformers.__version__),
                   gpu=torch.cuda.get_device_name() if gpu else "none")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("steps_done", "seconds_per_step", "peak_gpu_memory_gb", "best")}, indent=2))
    if a.overfit:
        loss = summary["train_loss"][-1][1]
        if loss > 0.1:
            raise SystemExit(f"BUG CHECK FAILED: loss on {len(train_set)} clips is still {loss:.3f}. Do not start real training.")
        print(f"BUG CHECK PASSED: loss on {len(train_set)} clips fell to {loss:.4f}")


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="openai/whisper-small")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="runs/train")
    p.add_argument("--langs", nargs="+", default=list(LANGS))
    p.add_argument("--hours", type=float, default=0, help="hours per language; 0 = all")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--batch", type=int, default=16, help="per GPU")
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=0, help="overrides --epochs")
    p.add_argument("--eval-steps", type=int, default=500)
    p.add_argument("--skip-first-eval", action="store_true", help="do not score the untrained model first")
    p.add_argument("--patience", type=int, default=4, help="stop after this many validations without improvement")
    p.add_argument("--optim", default="adamw_torch", help="adamw_bnb_8bit saves memory on big models")
    p.add_argument("--lora-r", type=int, default=0, help="0 = full fine-tuning")
    p.add_argument("--no-grad-ckpt", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--join", action="store_true", help="fill each 30-second window with several short training clips")
    p.add_argument("--overfit", type=int, default=0, help="bug check on this many clips")
    p.add_argument("--hub", help="private Hugging Face repo for backups, e.g. name/indic-whisper-small")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--time-limit-h", type=float, default=10.5)
    p.add_argument("--seed", type=int, default=42)
    return p


if __name__ == "__main__":
    main(parser().parse_args())
