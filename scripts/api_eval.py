"""Score online speech-to-text services on the same clips, with the same scoring rule as our own models.

    python scripts/api_eval.py --service sarvam --mode verbatim --sets test_fleurs --limit 100

Keys are read from .env and never printed. Every answer is saved at once in <out>/<service>_<mode>.jsonl, so a
stopped run continues where it was and no clip is paid for twice. Writes <service>_<mode>.csv like evaluate.py.
"""
import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from audio import from_flac, open_clips, split, to_flac
from evaluate import SETS, write
from normalize import LANGS, error_counts, normalize
from prepare_data import rank

ROOT = Path(__file__).parents[1]
# Best model of each service and its limits, from docs.sarvam.ai and docs.gnani.ai (December 2026).
SERVICES = {
    "sarvam": dict(url="https://api.sarvam.ai/speech-to-text", header="api-subscription-key", key="SARVAM_API_KEY",
                   file="file", mode="mode", model="saaras:v4", per_second=2.3, workers=6),
    "gnani": dict(url="https://api.vachana.ai/stt/v3", header="X-API-Key-ID", key="GNANI_API_KEY",
                  file="audio_file", mode="format", model="prisma-v3.0", per_second=0.95, workers=3),
}
MAX_REQUEST_SECONDS = 30  # both services


class OutOfCredit(Exception):
    pass


def read_key(name, path=ROOT / ".env"):
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        k, _, v = line.partition("=")
        if k.strip() == name and v.strip():
            return v.strip().strip("\"'")
    raise SystemExit(f"{name} is missing in {path}")


class Client:
    def __init__(self, service, mode, key, tries=6):
        self.s, self.mode, self.key, self.tries = SERVICES[service], mode, key, tries
        self.lock, self.next = threading.Lock(), 0.0

    def wait_for_slot(self):
        with self.lock:
            now = time.monotonic()
            self.next = max(self.next, now) + 1 / self.s["per_second"]
            wait = self.next - 1 / self.s["per_second"] - now
        time.sleep(max(0, wait))

    def send(self, flac, lang):
        """One request -> the service's answer. Busy or broken servers are retried, an empty account stops the run."""
        for attempt in range(self.tries):
            self.wait_for_slot()
            try:
                r = requests.post(self.s["url"], headers={self.s["header"]: self.key}, timeout=90,
                                  files={self.s["file"]: ("clip.flac", flac, "audio/flac")},
                                  data={"model": self.s["model"], "language_code": f"{lang}-IN", self.s["mode"]: self.mode})
            except (requests.ConnectionError, requests.Timeout) as e:
                problem = type(e).__name__
            else:
                if r.status_code == 200:
                    return r.json()
                problem = f"HTTP {r.status_code}: {r.text[:300]}"
                if r.status_code == 402:
                    raise OutOfCredit(problem)
                if r.status_code != 429 and r.status_code < 500:
                    raise RuntimeError(problem)
            time.sleep(min(2 ** attempt, 20))
        raise RuntimeError(f"no answer after {self.tries} tries, last problem: {problem}")

    def transcribe(self, clip):
        wav = from_flac(clip["audio"])
        pieces = [to_flac(w) for w in split(wav, clip["lang"])] if clip["duration"] > MAX_REQUEST_SECONDS else [clip["audio"]]
        answers = [self.send(p, clip["lang"]) for p in pieces]
        if any(a.get("truncated") for a in answers):
            raise RuntimeError("the service cut the transcript short")
        return dict(text=" ".join(a["transcript"].strip() for a in answers).strip(), model=answers[0].get("model", self.s["model"]))


def in_fair_order(groups, limit=0):
    """Fixed random order that takes from every group in proportion, so a run that stops early is still balanced."""
    placed = []
    for name, ids in groups.items():
        ids = sorted(ids, key=rank)[:limit or None]
        placed += [((n + 0.5) / len(ids), name, i) for n, i in enumerate(ids)]
    return [(name, i) for _, name, i in sorted(placed)]


def read_answers(path):
    if not path.exists():
        return {}
    return {a["id"]: a for a in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def collect(client, clips, order, path):
    """Send every clip that has no saved answer yet. Returns the problems."""
    done, lock, stop, problems = read_answers(path), threading.Lock(), threading.Event(), {}

    def one(item):
        name, i = item
        if i in done or stop.is_set():
            return
        try:
            answer = client.transcribe(clips[name][i])
        except OutOfCredit as e:
            stop.set()
            problems["credit"] = str(e)
        except Exception as e:  # reported below and tried again on the next run, never scored as an empty answer
            problems[i] = str(e)
            if len(problems) >= 20:
                stop.set()
        else:
            with lock, open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(id=i, **answer), ensure_ascii=False) + "\n")
                done[i] = answer
                if len(done) % 100 == 0:
                    print(f"{len(done)} clips done", flush=True)

    with ThreadPoolExecutor(client.s["workers"]) as pool:
        list(pool.map(one, order))
    return problems


def score(name, clips, answers):
    rows = []
    for (test_set, lang), group in clips.items():
        for c in group.values():
            if c["id"] in answers:
                text = answers[c["id"]]["text"]
                ref, hyp = normalize(c["text"], lang), normalize(text, lang)
                rows.append(dict(model=name, test_set=test_set, lang=lang, id=c["id"], cluster=c["cluster"], duration=round(c["duration"], 2),
                                 reference=c["text"], prediction=text, reference_scored=ref, prediction_scored=hyp, **error_counts(ref, hyp)))
    return rows


def main(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{a.service}_{a.mode}"
    clips = {(s, l): {c["id"]: c for c in open_clips(Path(a.data) / f"{s}_{l}.arrow")} for s in a.sets for l in a.langs}
    order = in_fair_order({k: list(v) for k, v in clips.items()}, a.limit)
    hours = sum(clips[k][i]["duration"] for k, i in order) / 3600
    print(f"{name}: {len(order)} clips, {hours:.2f} hours", flush=True)
    client = Client(a.service, a.mode, read_key(SERVICES[a.service]["key"]))
    problems = collect(client, clips, order, out / f"{name}.jsonl")
    wanted = {i for _, i in order}
    rows = score(name, clips, {i: v for i, v in read_answers(out / f"{name}.jsonl").items() if i in wanted})
    if rows:
        write(out / f"{name}.csv", rows)
    for (s, l) in clips:
        part = [r for r in rows if (r["test_set"], r["lang"]) == (s, l)]
        if part:
            rate = lambda e, n: 100 * sum(r[e] for r in part) / sum(r[n] for r in part)
            print(f"{s} {l}: {len(part)} clips, WER {rate('word_errors', 'ref_words'):.1f}, CER {rate('char_errors', 'ref_chars'):.1f}")
    print(f"answered {len(rows)} of {len(order)}; problems: {len(problems)}", *list(problems.items())[:5], sep="\n")


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--service", required=True, choices=SERVICES)
    p.add_argument("--mode", required=True, choices=["verbatim", "transcribe"], help="numbers as words, or as digits")
    p.add_argument("--data", default=str(ROOT / "data"))
    p.add_argument("--out", default=str(ROOT / "results/api"))
    p.add_argument("--sets", nargs="+", default=list(SETS))
    p.add_argument("--langs", nargs="+", default=list(LANGS))
    p.add_argument("--limit", type=int, default=0, help="only this many clips per set and language")
    return p


if __name__ == "__main__":
    main(parser().parse_args())
