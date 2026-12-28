import csv
from types import SimpleNamespace

import numpy as np
import pytest

import compare
from evaluate import write
from normalize import error_counts


def results(path, wrong_words, clips=60, reference="एक दो तीन चार पाँच छह सात आठ नौ दस"):
    rows = []
    for i in range(clips):
        words = reference.split()
        words[:wrong_words] = ["गलत"] * wrong_words
        rows.append(dict(test_set="test_fleurs", lang="hi", id=str(i), cluster=f"s{i // 3}", reference=reference, prediction=" ".join(words),
                         reference_scored=reference, prediction_scored=" ".join(words), **error_counts(reference, " ".join(words))))
    write(path, rows)
    return str(path)


def test_table_has_the_right_numbers(tmp_path):
    compare.main(SimpleNamespace(before=results(tmp_path / "b.csv", 4), after=results(tmp_path / "a.csv", 1), out=tmp_path))
    with open(tmp_path / "before_after.csv", encoding="utf-8-sig") as f:
        row = next(csv.DictReader(f))
    assert (float(row["wer_before"]), float(row["wer_after"]), float(row["relative_wer_reduction"])) == (40.0, 10.0, 75.0)
    assert float(row["change_low"]) == float(row["change_high"]) == -30.0  # every clip improved equally, so no uncertainty
    assert (tmp_path / "before_after.md").read_text(encoding="utf-8").count("Random clip") + 3 <= 10


def test_a_worse_model_is_called_worse(tmp_path):
    compare.main(SimpleNamespace(before=results(tmp_path / "b.csv", 1), after=results(tmp_path / "a.csv", 4), out=tmp_path))
    assert "(worse)" in (tmp_path / "before_after.md").read_text(encoding="utf-8")


def test_noise_is_not_called_an_improvement():
    rng = np.random.default_rng(0)
    before, after = rng.integers(0, 5, 200), rng.integers(0, 5, 200)
    lo, hi = compare.interval(before, after, np.full(200, 10), np.arange(200) // 4)
    assert lo < 0 < hi


def test_different_clips_are_refused(tmp_path):
    with pytest.raises(SystemExit):
        compare.main(SimpleNamespace(before=results(tmp_path / "b.csv", 1), after=results(tmp_path / "a.csv", 1, clips=59), out=tmp_path))
