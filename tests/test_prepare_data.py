"""Builds tiny fake datasets full of traps and checks that nothing held out reaches training."""
import io
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

import prepare_data as pd
from audio import RATE, from_flac, open_clips

LETTERS = "कखगघचछजझटठडढतथदधनपफबभमयरलवशसह"


def sound(seconds, seed, rate=RATE):
    buf = io.BytesIO()
    sf.write(buf, np.random.default_rng(seed).normal(0, 0.1, int(seconds * rate)), rate, format="WAV")
    return buf.getvalue()


def sentence(n):
    rng = np.random.default_rng(n)
    return " ".join("".join(rng.choice(list(LETTERS), 4)) + "ी" for _ in range(6))


def row(n, speaker, text=None, seconds=3.0, audio=None, rate=RATE):
    return dict(audio_filepath=dict(bytes=audio or sound(seconds, n, rate), path="x.wav"), text=text or sentence(n),
                duration=seconds, speaker_id=speaker, scenario="Extempore", gender="Female")


@pytest.fixture
def fake(tmp_path, monkeypatch):
    root = tmp_path / "hub"

    def save(repo, name, rows):
        path = root / repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=7)  # several groups, like the real files

    save(pd.FL, "parquet-data/hi_in/test-0.parquet", [
        dict(id=i, audio=dict(bytes=sound(2, i), path=""), raw_transcription=sentence(i) + "।", gender=1) for i in range(5)])
    save(pd.IV, "hindi/valid-0.parquet", [row(100 + i, f"H{i // 4}") for i in range(80)])
    save(pd.KB, "hindi/valid-0.parquet", [row(300 + i, i // 4) for i in range(40)])
    good = [row(500 + i, f"T{i % 10}", rate=48000 if i % 2 else RATE) for i in range(40)]
    held = [row(700 + i, f"H{i}") for i in range(20)]
    traps = [row(800, "T1", text=sentence(2)),            # a FLEURS test sentence
             row(801, "T1", text="this is english text"), row(802, "T1", seconds=31.0), row(803, "T1", seconds=0.5),
             row(804, None), row(805, "T1", audio=b"not audio"), row(806, "T1", text="[noise]"),
             row(807, "T1", text="क ख", seconds=20.0),    # far too few words for the length
             row(808, "T1", text=sentence(808) + " हहहहह")]
    save(pd.IV, "hindi/train-0.parquet", good + held + traps)
    save(pd.KB, "hindi/train-0.parquet", [row(900 + i, 50 + i % 6) for i in range(30)])
    monkeypatch.setattr(pd, "list_files", lambda repo, prefix: sorted(
        p.relative_to(root / repo).as_posix() for p in (root / repo).rglob("*.parquet") if p.relative_to(root / repo).as_posix().startswith(prefix)))
    monkeypatch.setattr(pd, "fetch", lambda repo, name, folder: root / repo / name)
    return tmp_path / "data"


def test_build(fake):
    count = lambda text: 500 if "हहहहह" in text else 50
    stats = pd.build("hi", fake, hours=1, test_clips=20, val_clips=20, seed=1, count_tokens=count)
    dropped = stats["dropped_from_training"]
    for reason in ("wrong_script", "too_long", "too_short", "missing_speaker_id", "corrupt_audio", "empty_text", "text_audio_mismatch", "over_448_tokens"):
        assert dropped[reason] == 1, reason
    assert dropped["held_out_speaker"] > 0 and dropped["held_out_sentence"] == 1
    sets = stats["sets"]
    assert sets["test_fleurs"]["clips"] == 5 and sets["test_indicvoices"]["clips"] == 20 and sets["val"]["clips"] == 20
    train, test, val = (open_clips(fake / f"{s}_hi.arrow") for s in ("train", "test_indicvoices", "val"))
    assert not set(train["speaker"]) & (set(test["speaker"]) | set(val["speaker"])) and not set(test["speaker"]) & set(val["speaker"])
    assert {"indicvoices", "kathbath"} == set(train["source"]) == set(val["source"])
    for clip in train:  # 48 kHz clips really became 16 kHz, same length
        assert abs(len(from_flac(clip["audio"])) / RATE - 3.0) < 0.01
    assert len(list((fake / "listen").glob("hi_*.flac"))) == 5
    assert json.loads((fake / "stats_hi.json").read_text(encoding="utf-8"))["sets"]["train"]["clips"] == len(train)


def test_same_inputs_give_the_same_test_set(fake):
    ids = [pd.build("hi", fake / str(n), 1, 20, 20, 1, lambda t: 50) and open_clips(fake / str(n) / "test_indicvoices_hi.arrow")["id"] for n in (1, 2)]
    assert ids[0] == ids[1]


def test_indicvoices_fills_what_kathbath_lacks(fake):
    pd.build("hi", fake, hours=198 / 3600, test_clips=20, val_clips=20, seed=1, count_tokens=lambda t: 50)
    train = open_clips(fake / "train_hi.arrow")
    seconds = {s: sum(d for d, x in zip(train["duration"], train["source"]) if x == s) for s in ("kathbath", "indicvoices")}
    assert seconds["kathbath"] == pytest.approx(90)  # all it has, less than its half of 99
    assert sum(seconds.values()) == pytest.approx(198)


def test_training_amount_never_changes_the_test_set(fake):
    """Lets us add training data later and still compare with earlier scores."""
    for name, hours in (("a", 0.01), ("b", 1)):
        pd.build("hi", fake / name, hours, 20, 20, 1, lambda t: 50)
    for s in ("test_fleurs", "test_indicvoices", "val"):
        assert (fake / "a" / f"{s}_hi.arrow").read_bytes() == (fake / "b" / f"{s}_hi.arrow").read_bytes()


def test_long_labels_are_dropped():
    assert pd.text_problem(sentence(1), 3.0, "hi", lambda t: 449) == "over_448_tokens"
    assert pd.text_problem(sentence(1), 3.0, "hi", lambda t: 448) is None
