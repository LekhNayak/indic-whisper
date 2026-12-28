"""Runs every notebook cell with the heavy commands replaced, so wrong options or missing files show up here, not on Kaggle."""
import csv
import importlib
import json
import re
import shlex
import subprocess
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "kaggle"))
import build_notebooks as nb

for script in ("train", "evaluate", "prepare_data", "compare", "export"):  # load the real libraries before any stand-ins
    importlib.import_module(script)

LANGS = ("hi", "mr", "gu")


def fake_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class Kaggle:
    """Pretends to be Kaggle: checks every command's options with the real script's parser and writes small fake results."""

    joining_helps, seconds = True, 1.0

    def __init__(self, root):
        self.root, self.commands = root, []

    def run(self, cmd, log=None, must_work=True):
        self.commands.append(cmd)
        found = re.search(r"scripts/(\w+)\.py(.*)", cmd, re.S)
        if found:
            name = found.group(1)
            a = importlib.import_module(name).parser().parse_args(shlex.split(found.group(2)))
            getattr(self, name)(a)
        return True

    def prepare_data(self, a):
        out = Path(a.out)
        (out / "listen").mkdir(parents=True, exist_ok=True)
        for s in ("train", "val", "test_fleurs", "test_indicvoices"):
            (out / f"{s}_{a.lang}.arrow").write_bytes(b"x")
        sets = {s: dict(clips=1000, hours=1.0, speakers=5) for s in ("train", "val", "test_fleurs", "test_indicvoices")}
        (out / f"stats_{a.lang}.json").write_text(json.dumps(dict(lang=a.lang, sets=sets, dropped_from_training={"too_long": 1})))
        (out / f"held_out_ids_{a.lang}.csv").write_text("x")
        (out / "listen" / f"{a.lang}.txt").write_text(f"{a.lang}_1.flac text")
        (out / "listen" / f"{a.lang}_1.flac").write_bytes(b"x")

    def evaluate(self, a):
        assert Path(a.data, "test_fleurs_hi.arrow").exists()
        rows = [dict(model=a.name, test_set=t, lang=l, wer=50.0, word_errors=1, reference="a", prediction="b") for t in ("test_fleurs", "test_indicvoices") for l in LANGS]
        for suffix in ("", "_summary", "_silence"):
            fake_csv(Path(a.out) / f"{a.name}{suffix}.csv", rows)

    def compare(self, a):
        assert Path(a.before).exists() and Path(a.after).exists()
        (Path(a.out) / "before_after.md").write_text("table")

    def train(self, a):
        assert Path(a.data, "train_hi.arrow").exists()
        out = Path(a.out)
        (out / "best").mkdir(parents=True, exist_ok=True)
        (out / "best" / "model.safetensors").write_bytes(b"x")
        stopped = a.time_limit_h < 1
        wer = 30 + a.lr * 1e4 if a.join and self.joining_helps else 40 + a.lr * 1e5
        s = dict(train_clips=1000, train_windows=400 if a.join else 1000, steps_done=5 if stopped else a.max_steps or 100, resumed_from="hub" if a.resume else None, seconds_per_step=self.seconds, clips_per_step=a.batch * 2 * a.accum,
                 peak_gpu_memory_gb=9.0, validation=[dict(wer_avg=90.0, step=0), dict(wer_avg=wer, step=100)], best=dict(step=100, wer_avg=wer, runtime=100.0))
        (out / "summary.json").write_text(json.dumps(s))

    def export(self, a):
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "model.bin").write_bytes(b"x")


def play(name, root, monkeypatch, attached=()):
    """Execute one notebook. Its outputs land in root/<name>, which later notebooks can attach."""
    kaggle, work, inputs = Kaggle(root), root / name, root / f"input_{name}"
    work.mkdir()
    for other in attached:
        (inputs / other).parent.mkdir(parents=True, exist_ok=True)
        __import__("shutil").copytree(root / other, inputs / other)
    fakes = {"kaggle_secrets": types.SimpleNamespace(UserSecretsClient=lambda: types.SimpleNamespace(get_secret=lambda k: "token")),
             "IPython": types.ModuleType("IPython"), "IPython.display": types.SimpleNamespace(Audio=lambda x: x, Markdown=lambda x: x)}
    for k, v in fakes.items():
        monkeypatch.setitem(sys.modules, k, v)
    import huggingface_hub
    nothing = lambda *a, **k: None
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: types.SimpleNamespace(create_repo=nothing, upload_file=nothing, whoami=lambda: {"name": "me"}, auth_check=lambda *a, **k: None))
    best = root / "hub/best"
    best.mkdir(parents=True, exist_ok=True)
    (best / "config.json").write_text('{"d_model": 1280}')
    (best / "metrics.json").write_text('{"step": 3950, "wer_avg": 20.5}')
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **k: str(root / "hub"))
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout="Tesla T4, 15360 MiB\nTesla T4, 15360 MiB\n"))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: types.SimpleNamespace(terminate=lambda: None))
    monkeypatch.chdir(root)
    space = {"display": lambda *a: None}
    for c in nb.build(name)["cells"]:
        source = "".join(c["source"])
        if c["cell_type"] != "code":
            continue
        if source.startswith("%%writefile"):
            head, body = source.split("\n", 1)
            Path(head.split()[1]).write_text(body, encoding="utf-8")
            continue
        source = source.replace('"/kaggle/working"', repr(str(work))).replace('"/kaggle/input"', repr(str(inputs))).replace("/tmp/", (root / "tmp" / name).as_posix() + "/")
        exec(compile(source, name, "exec"), space)
        if "def pack(" in source:  # the setup cell: swap in the pretend commands
            space |= dict(run=kaggle.run, start=lambda cmd, log: kaggle.run(cmd), finish=lambda p, must_work=True: True)
            if name == "3_pilot":
                Path("results/gpu.csv").write_text("t, 0, 95, 9000\nt, 1, 93, 9000\n")
    return kaggle.commands


def test_all_notebooks_in_order(tmp_path, monkeypatch):
    play("1_prepare_data", tmp_path, monkeypatch)
    play("2_baseline", tmp_path, monkeypatch, ["1_prepare_data"])
    play("3_pilot", tmp_path, monkeypatch, ["1_prepare_data"])
    summary = json.loads((tmp_path / "3_pilot/results/pilot_summary.json").read_text())
    assert summary["best_lr"] == "1e-5" and summary["resume_works"] and summary["all_training_clips"] == 3000
    full = play("4_small_training", tmp_path, monkeypatch, ["1_prepare_data"])
    test, train = [c for c in full if "train.py" in c]
    assert "--join" in test and "--hub" not in test
    assert "--join" in train and "--lr 1e-4 --max-steps 3286" in train  # 4 passes of 65,735 clips in 40% as many windows, 32 per step
    turbo = play("4_turbo_training", tmp_path, monkeypatch, ["1_prepare_data"])
    a, b, lone, train = [c for c in turbo if "train.py" in c]
    assert "--join --lr 3e-5" in a and "--join --lr 1e-4" in b and "--lr 3e-5" in lone and "--join" not in lone
    assert "--join" in train and "--lr 3e-5 --max-steps 6573" in train and "-turbo-round1" in train  # 16 clips per step, so twice the steps
    before, after, _ = [c for c in play("5_final_test", tmp_path, monkeypatch, ["1_prepare_data"]) if "scripts/" in c]
    assert "--model openai/whisper-large-v3-turbo --name before" in before and "hub/best' --name after" in after
    for name, zips in {"1_prepare_data": ["results_1_data"], "2_baseline": ["results_2_baseline"], "3_pilot": ["results_3_pilot"],
                       "4_small_training": ["results_4_small-round1", "demo_models"], "5_final_test": ["results_5_final_turbo-round1"]}.items():
        for z in zips:
            assert (tmp_path / name / f"{z}.zip").exists()


def test_training_plan_when_joining_is_worse_and_time_is_short(tmp_path, monkeypatch):
    """At the pilot's real Turbo speed: lone clips are chosen, and the plan stays inside the 11 hours."""
    monkeypatch.setattr(Kaggle, "joining_helps", False)
    monkeypatch.setattr(Kaggle, "seconds", 6.485)
    play("1_prepare_data", tmp_path, monkeypatch)
    train = [c for c in play("4_turbo_training", tmp_path, monkeypatch, ["1_prepare_data"]) if "train.py" in c][-1]
    a = importlib.import_module("train").parser().parse_args(shlex.split(train.split("scripts/train.py")[1]))
    assert not a.join and a.lr == 3e-5 and a.time_limit_h < 10.7
    assert 9 < a.max_steps * 6.485 / 3600 < a.time_limit_h - 11 * 220 / 3600  # steps plus all checks end before the limit


def test_notebook_command_runner(tmp_path, monkeypatch):
    """The real start/finish code: noisy parallel jobs must not freeze, and a failed job must stop the notebook."""
    code = nb.SETUP.replace('"/kaggle/working"', repr(str(tmp_path))).replace('"/kaggle/input"', repr(str(tmp_path / "input")))
    if sys.platform == "win32":
        code = code.replace('executable="/bin/bash", ', "")
    for k in ("HF_HOME", "TOKENIZERS_PARALLELISM", "PYTHONUNBUFFERED", "HF_HUB_DISABLE_PROGRESS_BARS"):
        monkeypatch.setenv(k, "x")
    monkeypatch.chdir(tmp_path)
    exec(code, space := {})
    noisy = f'"{sys.executable}" -c "print((chr(120) * 99 + chr(10)) * 5000)"'  # half a megabyte, far more than a pipe holds
    first, second = space["start"](noisy, "a"), space["start"](noisy, "b")
    assert space["finish"](second) and space["finish"](first)
    assert (tmp_path / "results" / "a.log").stat().st_size > 400_000
    fails = f'"{sys.executable}" -c "raise SystemExit(3)"'
    assert space["run"](fails, "c", must_work=False) is False
    with pytest.raises(RuntimeError):
        space["run"](fails, "c")
    monkeypatch.chdir(nb.ROOT)


@pytest.mark.parametrize("name", nb.NOTEBOOKS)
def test_saved_notebook_is_up_to_date(name):
    saved = json.loads((nb.ROOT / "kaggle" / f"{name}.ipynb").read_text(encoding="utf-8"))
    assert saved == nb.build(name), "run: python kaggle/build_notebooks.py"
