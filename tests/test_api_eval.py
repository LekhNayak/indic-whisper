from types import SimpleNamespace

import numpy as np
import pytest

import api_eval
from audio import RATE, to_flac


def clip(i, seconds=1):
    return dict(id=i, lang="hi", cluster=i, duration=seconds, text="एक दो", audio=to_flac(np.zeros(seconds * RATE, np.float32)))


@pytest.fixture
def service(monkeypatch):
    """A fake service: give it a list of (status, body) answers, it records how often it was called."""
    fake = SimpleNamespace(answers=[], calls=0)

    def post(url, **_):
        fake.calls += 1
        status, body = fake.answers.pop(0) if len(fake.answers) > 1 else fake.answers[0]
        return SimpleNamespace(status_code=status, text=str(body), json=lambda: body)
    monkeypatch.setattr(api_eval.requests, "post", post)
    monkeypatch.setattr(api_eval.time, "sleep", lambda _: None)
    return fake


def run(path, clips, key="secret-key"):
    groups = {("test_fleurs", "hi"): {c["id"]: c for c in clips}}
    order = api_eval.in_fair_order({k: list(v) for k, v in groups.items()})
    return api_eval.collect(api_eval.Client("gnani", "verbatim", key), groups, order, path)


def test_busy_server_is_retried_and_no_clip_is_paid_for_twice(service, tmp_path):
    service.answers = [(429, "busy"), (200, {"transcript": "एक दो"})]
    assert run(tmp_path / "a.jsonl", [clip("a")]) == {} and service.calls == 2
    assert run(tmp_path / "a.jsonl", [clip("a")]) == {} and service.calls == 2
    assert api_eval.read_answers(tmp_path / "a.jsonl")["a"]["text"] == "एक दो"


def test_empty_account_stops_the_run_and_failures_are_not_scored(service, tmp_path):
    service.answers = [(402, "no credit")]
    problems = run(tmp_path / "a.jsonl", [clip(str(i)) for i in range(50)])
    assert "credit" in problems and service.calls <= 3 and api_eval.read_answers(tmp_path / "a.jsonl") == {}
    service.answers = [(400, "bad request")]
    assert list(run(tmp_path / "b.jsonl", [clip("a")])) == ["a"] and api_eval.read_answers(tmp_path / "b.jsonl") == {}


def test_long_clip_is_sent_in_pieces(service, tmp_path):
    service.answers = [(200, {"transcript": "एक"})]
    run(tmp_path / "a.jsonl", [clip("a", 40)])
    assert service.calls == 2 and api_eval.read_answers(tmp_path / "a.jsonl")["a"]["text"] == "एक एक"


def test_any_early_part_of_the_order_is_balanced():
    order = api_eval.in_fair_order({"small": [f"s{i}" for i in range(100)], "big": [f"b{i}" for i in range(300)]})
    assert len(order) == 400 and abs(sum(name == "small" for name, _ in order[:80]) - 20) <= 1
    assert len(api_eval.in_fair_order({"small": ["a", "b", "c"], "big": ["d"]}, limit=2)) == 3
