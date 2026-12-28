"""Writes the Kaggle notebooks. Each one carries the project scripts inside it, so nothing else needs uploading.

Run after changing any script:  python kaggle/build_notebooks.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).parents[1]

SETUP = '''
import glob, json, os, shutil, subprocess, sys, threading, time
from pathlib import Path

WORK, INPUT = Path("/kaggle/working"), Path("/kaggle/input")
BEGAN = time.time()
os.chdir(WORK)
Path("scripts").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)
os.environ.update(HF_HOME="/tmp/hf", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1", HF_HUB_DISABLE_PROGRESS_BARS="1")

def start(cmd, log):
    """Run a command in the background. Its output is shown here as it arrives and saved in results/<log>.log."""
    print("$", cmd, flush=True)
    proc = subprocess.Popen(cmd, shell=True, executable="/bin/bash", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")

    def show():
        with open(f"results/{log}.log", "a", encoding="utf-8") as f:
            for line in proc.stdout:
                print(line, end="")
                f.write(line)
    proc.reader = threading.Thread(target=show)
    proc.reader.start()
    return proc

def finish(proc, must_work=True):
    """Wait for a command, and stop the notebook if it failed."""
    proc.reader.join()
    if proc.wait() and must_work:
        raise RuntimeError("This step failed. Send Claude the error text above.")
    return proc.returncode == 0

def run(cmd, log, must_work=True):
    return finish(start(cmd, log), must_work)

def find(name):
    hits = sorted(glob.glob(f"{INPUT}/**/{name}", recursive=True))
    if not hits:
        raise RuntimeError(f"Could not find {name}. Click 'Add Input' and attach the output of the earlier notebook (see the steps at the top).")
    return Path(hits[0])

def pack(name):
    shutil.make_archive(name, "zip", "results")
    print(f"\\nDONE. Download {name}.zip from the Output tab and give it to Claude.")
'''

TOKEN = '''
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")  # stays in Kaggle Secrets, never printed
from huggingface_hub import HfApi
USER = HfApi().whoami()["name"]
print("Hugging Face login works.")
'''

INSTALL = '''
run("pip install -q -r requirements-kaggle.txt", "install")
run("python -c \\"import torch, transformers, sys; print('python', sys.version.split()[0], '| torch', torch.__version__, '| transformers', transformers.__version__)\\"", "install")
'''

GPUS = '''
names = subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip().splitlines()
print(names)
if len(names) != 2:
    raise RuntimeError("Two GPUs are needed. In Settings > Accelerator choose 'GPU T4 x2', then run again.")
'''

STEPS_DATA = '''# 1. Prepare the data

**Settings:** Accelerator **None** (no GPU needed, so this uses none of your GPU hours) · Internet **On** · Secret **HF_TOKEN** attached.

**Before running:** accept the terms on both pages while logged in to Hugging Face:
[IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) and [Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath).

Then click **Save Version > Save & Run All**. The output is private to you and is used by every later notebook.'''

DATA = ['''
HOURS = 40  # per language: half natural speech, half mostly prepared speech
''', '''
for repo in ("ai4bharat/IndicVoices", "ai4bharat/Kathbath"):
    try:
        HfApi().auth_check(repo, repo_type="dataset")
        print("Access OK:", repo)
    except Exception:
        raise RuntimeError(f"No access yet. Open https://huggingface.co/datasets/{repo}, accept the terms with the same account as your token, and run again.") from None
''', '''
jobs = [start(f"python scripts/prepare_data.py --lang {l} --out data --hours {HOURS}", f"data_{l}") for l in ("hi", "mr", "gu")]
worked = [finish(j, must_work=False) for j in jobs]
if not all(worked):
    raise RuntimeError("Data preparation failed for a language. Send Claude the error text above.")
''', '''
import pandas as pd
stats = [json.loads(Path(f"data/stats_{l}.json").read_text(encoding="utf-8")) for l in ("hi", "mr", "gu")]
print("Clips, hours and speakers")
display(pd.DataFrame([dict(lang=s["lang"], set=k, clips=v["clips"], hours=v["hours"], speakers=v["speakers"]) for s in stats for k, v in s["sets"].items()]))
print("Clips dropped from training, by reason")
display(pd.DataFrame({s["lang"]: s["dropped_from_training"] for s in stats}).fillna(0).astype(int))
''', '''
from IPython.display import Audio
for l in ("hi", "mr", "gu"):  # listen: does the text match the voice?
    for line in Path(f"data/listen/{l}.txt").read_text(encoding="utf-8").splitlines():
        print(line)
        display(Audio(f"data/listen/{line.split()[0]}"))
''', '''
for f in [*glob.glob("data/*.json"), *glob.glob("data/*.csv"), *glob.glob("data/listen/*")]:
    shutil.copy(f, "results")
pack("results_1_data")
''']

STEPS_BASE = '''# 2. Baseline: the "before" scores

**Settings:** Accelerator **GPU T4 x2** · Internet **On**.

**Add Input:** the output of notebook **1**.

Then click **Save Version > Save & Run All**. No training happens here: three original Whisper models are scored on the fixed test sets.'''

BASE = ['''
DATA = find("test_fleurs_hi.arrow").parent
cmd = "CUDA_VISIBLE_DEVICES={gpu} python scripts/evaluate.py --model openai/whisper-{m} --name {m} --data '{d}' --out results/baseline --batch {b}"
gpu1 = start(cmd.format(gpu=1, m="large-v3-turbo", d=DATA, b=16), "baseline_gpu1")
run(cmd.format(gpu=0, m="small", d=DATA, b=16), "baseline_gpu0")
run(cmd.format(gpu=0, m="medium", d=DATA, b=16), "baseline_gpu0")
finish(gpu1)
''', '''
import pandas as pd
table = pd.concat([pd.read_csv(f) for f in glob.glob("results/baseline/*_summary.csv")])
table.to_csv("results/baseline/all_models.csv", index=False)
display(table.sort_values(["test_set", "lang", "wer"]))
''', '''
pd.set_option("display.max_colwidth", 200)
small = pd.read_csv("results/baseline/small.csv")
for l in ("hi", "mr", "gu"):
    print("5 sample errors:", l)
    wrong = small[(small.lang == l) & (small.word_errors > 0)]
    display(wrong.sample(min(5, len(wrong)), random_state=0)[["test_set", "reference", "prediction"]])
display(pd.concat([pd.read_csv(f) for f in glob.glob("results/baseline/*_silence.csv")]))
pack("results_2_baseline")
''']

STEPS_PILOT = '''# 3. Pilot: prove the training works before spending real GPU hours

**Settings:** Accelerator **GPU T4 x2** · Internet **On** · Secret **HF_TOKEN** attached (it needs **write** permission).

**Add Input:** the output of notebook **1**.

Then click **Save Version > Save & Run All**. Steps: bug check on about 20 clips, three learning rates on 5 hours per language, a stop-and-resume test, and speed tests for the bigger Turbo model.'''

PILOT = ['''
DATA = find("train_hi.arrow").parent
TRAIN = f"accelerate launch --multi_gpu --num_processes 2 --num_machines 1 --mixed_precision fp16 --dynamo_backend no scripts/train.py --data '{DATA}'"
gpu_log = subprocess.Popen("nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 10 > results/gpu.csv", shell=True)

def summary(name):
    s = json.loads(Path(f"/tmp/runs/{name}/summary.json").read_text())
    Path(f"results/{name}.json").write_text(json.dumps(s, indent=2))
    return s
''', '''
# Bug check: the model must be able to memorise a handful of clips. If it cannot, the notebook stops here.
run(f"{TRAIN} --out /tmp/runs/overfit --overfit 20 --batch 4 --max-steps 200 --lr 1e-4", "overfit")
summary("overfit")
''', '''
LRS = ["1e-5", "5e-5", "2e-4"]
for lr in LRS:
    if run(f"{TRAIN} --out /tmp/runs/lr_{lr} --hours 5 --epochs 2 --eval-steps 150 --lr {lr}", f"lr_{lr}", must_work=False):
        summary(f"lr_{lr}")
    shutil.rmtree(f"/tmp/runs/lr_{lr}", ignore_errors=True)
pilot = {lr: json.loads(Path(f"results/lr_{lr}.json").read_text()) for lr in LRS if Path(f"results/lr_{lr}.json").exists()}
pilot = {lr: s for lr, s in pilot.items() if s["best"]}
if not pilot:
    raise RuntimeError("No learning rate finished. Send Claude the error text above.")
best_lr = min(pilot, key=lambda lr: pilot[lr]["best"]["wer_avg"])
''', '''
# Stop-and-resume test: stop early on purpose, then continue from the Hugging Face backup.
HUB = f"{USER}/indic-whisper-resume-test"
opts = f"--hours 0.5 --max-steps 40 --eval-steps 40 --hub {HUB}"
run(f"{TRAIN} --out /tmp/runs/stop {opts} --time-limit-h 0.02", "resume")
first = summary("stop")
run(f"{TRAIN} --out /tmp/runs/resume {opts} --resume", "resume")
second = summary("resume")
resume_ok = first["steps_done"] < 40 and second["steps_done"] == 40 and bool(second["resumed_from"])
print("Stopped at step", first["steps_done"], "| finished at step", second["steps_done"], "| resume works:", resume_ok)
''', '''
# How fast is the bigger model, and does it fit? Needed to plan the next round. Failing here is allowed.
turbo = "--model openai/whisper-large-v3-turbo --batch 8 --hours 0.5 --max-steps 30 --eval-steps 30"
for name, extra in {"turbo_full": "--optim adamw_bnb_8bit --lr 1e-5", "turbo_lora": "--lora-r 32 --lr 1e-4"}.items():
    if run(f"{TRAIN} --out /tmp/runs/{name} {turbo} {extra}", name, must_work=False):
        summary(name)
    shutil.rmtree(f"/tmp/runs/{name}", ignore_errors=True)
''', '''
import pandas as pd
gpu_log.terminate()
clips = sum(json.loads((DATA / f"stats_{l}.json").read_text(encoding="utf-8"))["sets"]["train"]["clips"] for l in ("hi", "mr", "gu"))
rows = [dict(run=n, val_wer_before=round(s["validation"][0]["wer_avg"], 2), val_wer_best=round(s["best"]["wer_avg"], 2) if s["best"] else None,
             seconds_per_step=s["seconds_per_step"], clips_per_step=s["clips_per_step"], peak_gpu_gb=s["peak_gpu_memory_gb"],
             hours_for_one_pass_of_all_data=round(clips / s["clips_per_step"] * s["seconds_per_step"] / 3600, 2))
        for n in [f"lr_{x}" for x in LRS] + ["turbo_full", "turbo_lora"] if Path(f"results/{n}.json").exists()
        for s in [json.loads(Path(f"results/{n}.json").read_text())]]
gpu = pd.read_csv("results/gpu.csv", header=None, names=["time", "gpu", "busy_percent", "memory_mb"])
busy = gpu.groupby("gpu").busy_percent.mean().round(0).to_dict()
result = dict(best_lr=best_lr, seconds_per_step=pilot[best_lr]["seconds_per_step"], clips_per_step=pilot[best_lr]["clips_per_step"],
              all_training_clips=clips, resume_works=resume_ok, average_gpu_use_percent=busy, runs=rows)
Path("results/pilot_summary.json").write_text(json.dumps(result, indent=2))
display(pd.DataFrame(rows))
print("Best learning rate:", best_lr, "| average GPU use:", busy, "| resume works:", resume_ok)
pack("results_3_pilot")
''']

STEPS_FULL = '''# 4. Full training: Whisper {title}

**Settings:** Accelerator **GPU T4 x2** · Internet **On** · Secret **HF_TOKEN** attached (write permission).

**Add Input:** the output of notebook **1**. The pilot's numbers are already filled in below.

Then click **Save Version > Save & Run All**. {tests} After that it trains, and plans its length so that the whole notebook takes at most about **{hours} hours**. Everything is backed up to your private Hugging Face repo. If it was cut off, set `RESUME = True` and run it again.'''

# In the pilot, Small did almost equally well with 5e-5 and 2e-4. The middle is safer for a long run.
SMALL = '''
NAME = "small-round1"  # backup goes to the private repo indic-whisper-<NAME>; every training run needs its own name
MODEL = "openai/whisper-small"
OPTIONS = "--batch 16 --patience 6"
TOTAL_HOURS = 5.0      # the whole notebook, so it cannot eat the GPU quota
MAX_PASSES = 4         # at most this many passes over the data
RESUME = False         # True = continue a run that was cut off
'''
SMALL_TESTS = '''
def choose():
    """Does filling each window with several clips help? Same steps and learning rate as the pilot run, so the same GPU time."""
    pilot = dict(best=dict(wer_avg=36.11, runtime=152), seconds_per_step=3.055, clips_per_step=32, train_windows=1, train_clips=1)  # results_3_pilot.zip, lr_2e-4
    joined = short_run("joined", "--join --lr 2e-4", steps=516, hours=10)
    join = bool(joined) and joined["best"]["wer_avg"] < pilot["best"]["wer_avg"]
    return "1e-4", join, joined if join else pilot
'''
# Batch 8 came within 700 MB of the GPU's limit in the pilot, so Turbo trains on 4 clips at a time and updates after two rounds.
TURBO = '''
NAME = "turbo-round1"  # backup goes to the private repo indic-whisper-<NAME>; every training run needs its own name
MODEL = "openai/whisper-large-v3-turbo"
OPTIONS = "--batch 4 --accum 2 --optim adamw_bnb_8bit --patience 6"
TOTAL_HOURS = 11.0     # the whole notebook; Kaggle stops a session after 12 hours
MAX_PASSES = 4         # at most this many passes over the data
RESUME = False         # True = continue a run that was cut off
'''
TURBO_TESTS = '''
def choose():
    """Two learning rates with joined clips, then the better one again with lone clips. Same number of steps each time."""
    tests = {lr: short_run(f"joined_{lr}", f"--join --lr {lr}", steps=200, hours=6) for lr in ("3e-5", "1e-4")}
    tests = {lr: s for lr, s in tests.items() if s}
    if not tests:
        raise RuntimeError("No short test finished. Send Claude the error text above.")
    lr = min(tests, key=lambda x: tests[x]["best"]["wer_avg"])
    lone = short_run("lone", f"--lr {lr}", steps=200, hours=6)
    join = not lone or tests[lr]["best"]["wer_avg"] < lone["best"]["wer_avg"]
    return lr, join, tests[lr] if join else lone
'''

FULL_TOOLS = '''
DATA = find("train_hi.arrow").parent
TRAIN = f"accelerate launch --multi_gpu --num_processes 2 --num_machines 1 --mixed_precision fp16 --dynamo_backend no scripts/train.py --data '{DATA}' --model {MODEL} {OPTIONS}"
HUB = f"{USER}/indic-whisper-{NAME}"
CLIPS = 65735  # training clips in results_1_data.zip
CHECKS = 10    # how often the full run is scored on the validation clips

def hours_left():
    return TOTAL_HOURS - (time.time() - BEGAN) / 3600

def short_run(name, options, steps, hours):
    """Train briefly on part of the data. Returns the summary, or None if it failed."""
    ok = run(f"{TRAIN} --out /tmp/test --skip-first-eval --hours {hours} --max-steps {steps} --eval-steps {steps} {options}", f"test_{name}", must_work=False)
    s = json.loads(Path("/tmp/test/summary.json").read_text()) if ok else None
    shutil.rmtree("/tmp/test", ignore_errors=True)
    if s:
        Path(f"results/test_{name}.json").write_text(json.dumps(s, indent=2))
        print(f"TEST {name}: average validation WER {s['best']['wer_avg']:.1f}" if s["best"] else f"TEST {name}: no result")
    return s if s and s["best"] else None
'''
FULL = ['''
if RESUME:
    from huggingface_hub import hf_hub_download
    plan = json.loads(Path(hf_hub_download(HUB, "plan.json")).read_text())
else:
    lr, join, test = choose()
    one_pass = CLIPS * test["train_windows"] / test["train_clips"] / test["clips_per_step"]
    # Set aside 0.4 h for start-up and export, and for every check its own time plus 2 minutes for the backup.
    training = hours_left() - 0.4 - (CHECKS + 1) * (test["best"]["runtime"] + 120) / 3600
    steps = int(min(MAX_PASSES * one_pass, 0.95 * training * 3600 / test["seconds_per_step"]))
    if steps < 500:
        raise RuntimeError("Too little time left for a useful run. Send Claude the output above.")
    plan = dict(lr=lr, join=join, steps=steps, passes=round(steps / one_pass, 2))
    HfApi().create_repo(HUB, private=True, exist_ok=True)
    HfApi().upload_file(path_or_fileobj=json.dumps(plan).encode(), path_in_repo="plan.json", repo_id=HUB)  # a resumed run must use the same plan
Path("results/plan.json").write_text(json.dumps(plan, indent=2))
print("Plan:", plan)
run(f"{TRAIN} --out /tmp/run --lr {plan['lr']} --max-steps {plan['steps']} --eval-steps {-(-plan['steps'] // CHECKS)} --hub {HUB} "
    f"--time-limit-h {hours_left() - 0.4:.2f} {'--join' if plan['join'] else ''} {'--resume' if RESUME else ''}", "train")
shutil.copy("/tmp/run/summary.json", "results/summary.json")
''', '''
# Keep the best model, and make small versions of "before" and "after" for the demo, converted in exactly the same way.
shutil.copytree("/tmp/run/best", "model", dirs_exist_ok=True)
run(f"python scripts/export.py --model {MODEL} --out demo/before", "export")
run("python scripts/export.py --model model --out demo/after", "export")
shutil.make_archive("demo_models", "zip", "demo")
shutil.rmtree("demo")
''', '''
import pandas as pd
s = json.loads(Path("results/summary.json").read_text())
display(pd.DataFrame(s["validation"]).round(2))
print("Best step:", s["best"]["step"], "| best average validation WER:", round(s["best"]["wer_avg"], 2))
pack(f"results_4_{NAME}")
print("Also download demo_models.zip for the demo on your PC.")
''']

STEPS_FINAL = '''# 5. Final test: before and after

**Settings:** Accelerator **GPU T4 x2** · Internet **On** · Secret **HF_TOKEN** attached.

**Add Input:** the output of notebook **1**. The trained model comes from your private Hugging Face repo.

Then click **Save Version > Save & Run All**. No training happens here.

**Run this only once per model, when its training is finished.** If we looked at the test scores after every round and picked the best, the result would no longer be honest. Until then we compare rounds on the validation set.'''

FINAL = ['''
NAME = "turbo-round1"  # the trained model to test. Small ("small-round1") already had its one test on 2026-12-27

from huggingface_hub import snapshot_download
DATA = find("test_fleurs_hi.arrow").parent
MODEL = snapshot_download(f"{USER}/indic-whisper-{NAME}", allow_patterns="best/*") + "/best"
ORIGINAL = {768: "openai/whisper-small", 1280: "openai/whisper-large-v3-turbo"}[json.loads(Path(MODEL, "config.json").read_text())["d_model"]]
saved = json.loads(Path(MODEL, "metrics.json").read_text())
print(f"Testing {NAME}, saved at step {saved['step']} with validation WER {saved['wer_avg']:.1f}, against {ORIGINAL}")
shutil.copy(f"{MODEL}/metrics.json", "results/model_tested.json")
''', '''
# Both models are scored here, side by side on one GPU each, so they are certain to use identical code and settings.
before = start(f"CUDA_VISIBLE_DEVICES=1 python scripts/evaluate.py --model {ORIGINAL} --name before --data '{DATA}' --out results/final", "final_before")
run(f"CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py --model '{MODEL}' --name after --data '{DATA}' --out results/final", "final_after")
finish(before)
run("python scripts/compare.py --before results/final/before.csv --after results/final/after.csv --out results/final", "final")
''', '''
import pandas as pd
from IPython.display import Markdown
display(Markdown(Path("results/final/before_after.md").read_text(encoding="utf-8")))
display(pd.concat([pd.read_csv(f) for f in sorted(glob.glob("results/final/*_summary.csv"))]))
pack(f"results_5_final_{NAME}")
HfApi().upload_file(path_or_fileobj=f"results_5_final_{NAME}.zip", path_in_repo=f"results_5_final_{NAME}.zip", repo_id=f"{USER}/indic-whisper-{NAME}")
print("A copy of the zip is also in your private Hugging Face repo.")
''']

STEPS_DEMO = '''# 6. Live demo: before and after

Loads your **full fine-tuned model** from your private Hugging Face repo, next to the original Whisper. No training happens here.

**Settings:** Accelerator **GPU T4 x2** (or **None**: slower, but uses no GPU hours) · Internet **On** · Secret **HF_TOKEN** attached.

**Add Input (optional):** the output of notebook **1**, only needed for the random clip button, which is hidden without it.

Click **Run All** in the editor, not Save & Run All. After a few minutes a `gradio.live` link appears below. It works for as long as this session stays open, and anyone who has the link can use it. **Stop the session afterwards.**'''

NOTEBOOKS = {
    "1_prepare_data": (STEPS_DATA, DATA, ["audio", "normalize", "prepare_data"], False, True),
    "2_baseline": (STEPS_BASE, BASE, ["audio", "normalize", "asr", "evaluate"], True, False),
    "3_pilot": (STEPS_PILOT, PILOT, ["audio", "normalize", "asr", "train"], True, True),
    "4_small_training": (STEPS_FULL.format(title="Small", hours=5, tests="It first tests one idea for faster training, and uses it only if it beats the pilot."),
                         [SMALL, FULL_TOOLS, SMALL_TESTS, *FULL], ["audio", "normalize", "asr", "train", "export"], True, True),
    "4_turbo_training": (STEPS_FULL.format(title="Turbo", hours=11, tests="It starts with three short tests that choose the settings."),
                         [TURBO, FULL_TOOLS, TURBO_TESTS, *FULL], ["audio", "normalize", "asr", "train", "export"], True, True),
    "5_final_test": (STEPS_FINAL, FINAL, ["audio", "normalize", "asr", "evaluate", "compare"], True, True),
    "6_demo": (STEPS_DEMO, [], [], True, True),
}


def cell(kind, text):
    c = dict(cell_type=kind, metadata={}, source=text.strip("\n").splitlines(keepends=True))
    return c | (dict(outputs=[], execution_count=None) if kind == "code" else {})


def build(name):
    steps, body, scripts, gpu, token = NOTEBOOKS[name]
    embedded = [cell("code", f"%%writefile scripts/{s}.py\n" + (ROOT / "scripts" / f"{s}.py").read_text(encoding="utf-8")) for s in scripts]
    embedded.append(cell("code", "%%writefile requirements-kaggle.txt\n" + (ROOT / "requirements-kaggle.txt").read_text(encoding="utf-8")))
    cells = [cell("markdown", steps), cell("code", SETUP), *([cell("code", GPUS)] if gpu else []), *embedded, cell("code", INSTALL),
             *([cell("code", TOKEN)] if token else []), *[cell("code", c) for c in body]]
    if name == "6_demo":  # needs neither the project scripts nor two GPUs
        cells = [cell("markdown", steps), cell("code", (ROOT / "kaggle/interactive_test.py").read_text(encoding="utf-8"))]
    meta = dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"), language_info=dict(name="python"),
                kaggle=dict(accelerator="nvidiaTeslaT4" if gpu else "none", isGpuEnabled=gpu, isInternetEnabled=True,
                            language="python", sourceType="notebook", dataSources=[]))
    return dict(nbformat=4, nbformat_minor=4, metadata=meta, cells=cells)


if __name__ == "__main__":
    for name in NOTEBOOKS:
        (ROOT / "kaggle" / f"{name}.ipynb").write_text(json.dumps(build(name), indent=1, ensure_ascii=False), encoding="utf-8")
        print("wrote", name)
