"""Before/after table with confidence intervals, examples and error types.

    python scripts/compare.py --before results/baseline/small.csv --after results/final/after.csv --out results/final
"""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

LANGUAGE = {"hi": "Hindi", "mr": "Marathi", "gu": "Gujarati"}
TEST = {"test_fleurs": "FLEURS (read)", "test_indicvoices": "IndicVoices (natural)"}


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {(r["test_set"], r["lang"], r["id"]): r for r in csv.DictReader(f)}


def interval(before, after, words, clusters, rounds=5000, seed=0):
    """95% interval for (after - before) WER in points.

    Resamples whole speakers (or whole FLEURS sentences), because clips from one speaker are not independent.
    """
    names, which = np.unique(clusters, return_inverse=True)
    b, a, w = (np.bincount(which, weights=x) for x in (before, after, words))
    pick = np.random.default_rng(seed).integers(len(names), size=(rounds, len(names)))
    diff = 100 * (a[pick].sum(1) - b[pick].sum(1)) / w[pick].sum(1)
    return np.percentile(diff, [2.5, 97.5])


def error_types(rows):
    kinds = Counter()
    for r in rows:
        ref, hyp = r["reference_scored"].split(), r["prediction_scored"].split()
        for op in Levenshtein.editops(ref, hyp):
            if op.tag == "insert":
                kinds["extra word"] += 1
            elif op.tag == "delete":
                kinds["missing word"] += 1
            else:
                close = Levenshtein.distance(ref[op.src_pos], hyp[op.dest_pos]) == 1
                kinds["one character wrong (often a vowel sign)" if close else "different word"] += 1
    return kinds


def main(a):
    before, after, out = read(a.before), read(a.after), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if before.keys() != after.keys() or any(before[k]["reference"] != after[k]["reference"] for k in before):
        raise SystemExit("The two files were not scored on the same clips, so they cannot be compared.")
    groups = defaultdict(list)
    for k in before:
        groups[k[1], k[0]].append(k)
    table, md = [], ["# Before and after", "", f"Before: `{a.before}`. After: `{a.after}`. Lower is better.", "",
                     "| Language | Test set | Clips | WER before | WER after | CER before | CER after | Relative WER reduction | WER change, 95% interval |",
                     "|---|---|---|---|---|---|---|---|---|"]
    for (lang, test), keys in sorted(groups.items(), key=lambda g: (list(LANGUAGE).index(g[0][0]), g[0][1])):
        col = lambda d, name: np.array([float(d[k][name]) for k in keys])
        words, chars = col(before, "ref_words"), col(before, "ref_chars")
        wb, wa = col(before, "word_errors"), col(after, "word_errors")
        lo, hi = interval(wb, wa, words, [before[k]["cluster"] for k in keys])
        row = dict(language=LANGUAGE[lang], test_set=TEST.get(test, test), clips=len(keys),
                   wer_before=100 * wb.sum() / words.sum(), wer_after=100 * wa.sum() / words.sum(),
                   cer_before=100 * col(before, "char_errors").sum() / chars.sum(), cer_after=100 * col(after, "char_errors").sum() / chars.sum())
        row |= dict(relative_wer_reduction=100 * (1 - wa.sum() / wb.sum()) if wb.sum() else 0.0, change_low=lo, change_high=hi)
        table.append({k: round(float(v), 2) if isinstance(v, float) else v for k, v in row.items()})
        verdict = "" if hi < 0 else " (worse)" if lo > 0 else " (not a clear change)"
        md.append("| {language} | {test_set} | {clips} | {wer_before:.1f} | {wer_after:.1f} | {cer_before:.1f} | {cer_after:.1f} | {relative_wer_reduction:.0f}% | ".format(**row)
                  + f"{lo:+.1f} to {hi:+.1f}{verdict} |")
    md += ["", "Numbers are percentages. WER can be above 100 when a model writes many extra words.", ""]
    for lang in [x for x in LANGUAGE if any(g[0] == x for g in groups)]:
        keys = [k for k in before if k[1] == lang]
        gain = lambda k: (int(before[k]["word_errors"]) - int(after[k]["word_errors"])) / max(1, int(before[k]["ref_words"]))
        wrong = lambda k: int(after[k]["word_errors"]) / max(1, int(after[k]["ref_words"]))
        ranked, rng = sorted(keys, key=gain), np.random.default_rng(0)
        chosen = {k: "Got worse, or improved least" for k in ranked[:3]}
        for k in sorted(keys, key=wrong, reverse=True)[:3]:
            chosen.setdefault(k, "Still very wrong")
        for i in rng.permutation(len(keys)):
            if len(chosen) >= 10:
                break
            chosen.setdefault(keys[i], "Random clip")
        md += [f"## {LANGUAGE[lang]}: remaining errors", ""]
        kinds = error_types([after[k] for k in keys])
        md += [f"- {k}: {n} ({100 * n / kinds.total():.0f}%)" for k, n in kinds.most_common()]
        md += ["", f"## {LANGUAGE[lang]}: examples", "", "| Why shown | Correct text | Before | After |", "|---|---|---|---|"]
        cell = lambda s: (s[:300] + ("…" if len(s) > 300 else "")).replace("|", "/").replace("\n", " ")
        md += [f"| {why} | {cell(before[k]['reference'])} | {cell(before[k]['prediction'])} | {cell(after[k]['prediction'])} |" for k, why in chosen.items()]
        md.append("")
    (out / "before_after.md").write_text("\n".join(md), encoding="utf-8")
    with open(out / "before_after.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print("\n".join(md[:6 + len(table)]))


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--before", required=True)
    p.add_argument("--after", required=True)
    p.add_argument("--out", required=True)
    return p


if __name__ == "__main__":
    main(parser().parse_args())
