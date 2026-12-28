"""Our models next to online services, on exactly the clips that every one of them has answered.

    python scripts/api_compare.py --services results/api/gnani_verbatim.csv results/api/sarvam_verbatim.csv --out results/api/comparison.md
"""
import argparse
import csv
import io
import zipfile
from pathlib import Path

import numpy as np

from compare import LANGUAGE, TEST, interval, read

RESULTS = Path(__file__).parents[1] / "results"
OURS = {"Original Small": ("results_2_baseline.zip", "baseline/small.csv"),
        "Original Medium": ("results_2_baseline.zip", "baseline/medium.csv"),
        "Original Turbo": ("results_5_final_turbo-round1.zip", "final/before.csv"),
        "My Small": ("results_5_final_small-round1.zip", "final/after.csv"),
        "My Turbo": ("results_5_final_turbo-round1.zip", "final/after.csv")}


def read_zip(archive, member):
    text = zipfile.ZipFile(RESULTS / archive).read(member).decode("utf-8-sig")
    return {(r["test_set"], r["lang"], r["id"]): r for r in csv.DictReader(io.StringIO(text, newline=""))}


def main(a):
    models = {name: read_zip(*where) for name, where in OURS.items()} | {Path(p).stem: read(p) for p in a.services}
    keys = set.intersection(*(set(m) for m in models.values()))
    first = models["My Turbo"]
    if any(m[k]["reference_scored"] != first[k]["reference_scored"] for m in models.values() for k in keys):
        raise SystemExit("The correct texts differ between the files, so they cannot be compared.")
    groups = [(l, t) for l in LANGUAGE for t in TEST if any(k[:2] == (t, l) for k in keys)]
    chosen = {g: sorted(k for k in keys if k[:2] == g[::-1]) for g in groups}
    col = lambda model, g, name: np.array([float(models[model][k][name]) for k in chosen[g]])
    rate = lambda model, g, e, n: 100 * col(model, g, e).sum() / col(model, g, n).sum()
    md = [f"{len(keys)} clips. Percentages, lower is better.", ""]
    for title, e, n in (("WER", "word_errors", "ref_words"), ("CER", "char_errors", "ref_chars")):
        md += [f"## {title}", "", "| Language | Test set | Clips | " + " | ".join(models) + " |", "|---" * (3 + len(models)) + "|"]
        table = {g: [rate(m, g, e, n) for m in models] for g in groups}
        md += [f"| {LANGUAGE[g[0]]} | {TEST[g[1]]} | {len(chosen[g])} | " + " | ".join(f"{x:.1f}" for x in row) + " |" for g, row in table.items()]
        md += [f"| **Average** | | {len(keys)} | " + " | ".join(f"{x:.1f}" for x in np.mean(list(table.values()), axis=0)) + " |", ""]
    md += ["## My Turbo minus each service: WER in points, 95% interval (below 0 means My Turbo is better)", "",
           "| Language | Test set | " + " | ".join(list(models)[len(OURS):]) + " |", "|---" * (2 + len(a.services)) + "|"]
    for g in groups:
        clusters, cells = [first[k]["cluster"] for k in chosen[g]], []
        for service in list(models)[len(OURS):]:
            lo, hi = interval(col(service, g, "word_errors"), col("My Turbo", g, "word_errors"), col("My Turbo", g, "ref_words"), clusters)
            cells.append(f"{lo:+.1f} to {hi:+.1f}" + (" (My Turbo better)" if hi < 0 else " (service better)" if lo > 0 else " (not clear)"))
        md.append(f"| {LANGUAGE[g[0]]} | {TEST[g[1]]} | " + " | ".join(cells) + " |")
    Path(a.out).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--services", nargs="+", required=True)
    p.add_argument("--out", required=True)
    return p


if __name__ == "__main__":
    main(parser().parse_args())
