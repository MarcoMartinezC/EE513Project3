"""
The spot table for the report, from results/spots.csv and results/spot_thresholds.json written by
scripts/check_fabrication.py. Nothing is rerun.

    python scripts/spot_report.py

Per frame, F1 = 2 * matched / (reference spots + detected spots), with matched = recall * reference
spots: one number that rewards finding real features and penalizes reporting absent ones. Each
configuration's F1 is averaged over frames within a field, then given as mean ± sd over fields.

A configuration is excluded, with the reason printed, if its detector never reached the target
agreement between the two half-references on the tuning fields (its reference spots are not
reproducible), or if it has fewer than --min-spots reference spots per test frame.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fmd_denoise import metrics

REPO = Path(__file__).resolve().parents[1]
ORDER = ["noisy", "NLM", "BM3D", "N2N"]


def load():
    with open(REPO / "results" / "spots.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("field", "frame", "n_ref", "n_det", "false", "false_background"):
            r[k] = int(r[k])
        for k in ("recall", "brightness", "bg_sd", "bg_offset"):
            r[k] = float(r[k]) if r[k] not in ("", "nan") else np.nan
        matched = r["recall"] * r["n_ref"] if r["n_ref"] else 0.0
        r["f1"] = 2 * matched / (r["n_ref"] + r["n_det"]) if r["n_ref"] + r["n_det"] else np.nan
    return rows, json.loads((REPO / "results" / "spot_thresholds.json").read_text())


def per_field(rows, config, method, key):
    acc = {}
    for r in rows:
        if r["config"] == config and r["method"] == method and not np.isnan(r[key]):
            acc.setdefault(r["field"], []).append(r[key])
    return {f: float(np.mean(v)) for f, v in acc.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--min-spots", type=float, default=20)
    args = ap.parse_args()
    rows, thr = load()
    configs = sorted({r["config"] for r in rows})

    kept, print_excluded = [], []
    for c in configs:
        t = thr[c]
        chosen = next(x for x in t["tried"] if x["k"] == t["k"])
        n_ref = np.mean([r["n_ref"] for r in rows if r["config"] == c and r["method"] == "noisy"])
        if chosen["f1"] < t["target_f1"]:
            print_excluded.append(f"{c}: half-references agree only {chosen['f1']:.2f} at the strictest "
                                  f"threshold tried (k = {t['k']}), below {t['target_f1']}: spots not reproducible")
        elif n_ref < args.min_spots:
            print_excluded.append(f"{c}: {n_ref:.0f} reference spots per test frame, under {args.min_spots:.0f}")
        else:
            kept.append(c)

    print("Excluded from the spot comparison:")
    for line in print_excluded or ["none"]:
        print(f"  {line}")

    print("\nSpot F1 (higher is better), mean ± sd over test fields; recall and false spots per frame beside it")
    print("| configuration | reference spots per frame | " + " | ".join(f"{m} F1" for m in ORDER)
          + " | N2N − BM3D F1 | recall NLM / BM3D / N2N | false NLM / BM3D / N2N |")
    print("|---|---|" + "---|" * (len(ORDER) + 3))
    pooled = {m: [] for m in ORDER}
    pooled_diff = []
    for c in kept:
        n_ref = np.mean([r["n_ref"] for r in rows if r["config"] == c and r["method"] == "noisy"])
        f1 = {m: per_field(rows, c, m, "f1") for m in ORDER}
        cells = []
        for m in ORDER:
            mean, sd = metrics.mean_std(list(f1[m].values()))
            cells.append(f"{mean:.3f} ± {sd:.3f}")
            pooled[m] += list(f1[m].values())
        d = [f1["N2N"][f] - f1["BM3D"][f] for f in sorted(f1["BM3D"])]
        pooled_diff += d
        dm, dsd = metrics.mean_std(d)
        cells.append(f"{dm:+.3f} ± {dsd:.3f}")
        rec = [np.mean(list(per_field(rows, c, m, "recall").values())) for m in ("NLM", "BM3D", "N2N")]
        fal = [np.mean(list(per_field(rows, c, m, "false").values())) for m in ("NLM", "BM3D", "N2N")]
        cells.append(" / ".join(f"{v:.2f}" for v in rec))
        cells.append(" / ".join(f"{v:.0f}" for v in fal))
        print(f"| {c} | {n_ref:.0f} | " + " | ".join(cells) + " |")
    if len(kept) > 1 and len(pooled_diff) > 1:
        lo, hi = metrics.bootstrap_ci(pooled_diff)
        print(f"\nPooled over the {len(pooled_diff)} fields kept: N2N − BM3D F1 = {np.mean(pooled_diff):+.3f} "
              f"[{lo:+.3f}, {hi:+.3f}] (bootstrap 95%)")

    print("\nSpot brightness relative to the reference (median per frame), mean ± sd over fields, kept configurations")
    print("| configuration | " + " | ".join(ORDER) + " |")
    print("|---|" + "---|" * len(ORDER))
    for c in kept:
        cells = []
        for m in ORDER:
            mean, sd = metrics.mean_std(list(per_field(rows, c, m, "brightness").values()))
            cells.append(f"{mean:.3f} ± {sd:.3f}")
        print(f"| {c} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
