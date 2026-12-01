"""
The results table, from results/baseline_test.csv: every method on the test fields.

    python scripts/report.py                 # PSNR against the leave-one-out reference
    python scripts/report.py --corrected     # with the reference's own noise taken out

How the numbers are formed:
- a method's score on a field is its mean over the scored frames of that field;
- the Noise2Noise column averages the seeds' per-field scores, and "seed spread" is the standard
  deviation over seeds of each seed's mean over all test fields;
- "− BM3D" is the paired difference on the same fields: mean ± standard deviation over fields;
- the last row pools all 20 test fields, with a bootstrap 95% interval for the paired difference.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fmd_denoise import metrics
from fmd_denoise.evaluation import read_results

REPO = Path(__file__).resolve().parents[1]


def per_field(rows, key):
    """{(config, method): {field: mean over frames}}"""
    acc = {}
    for r in rows:
        acc.setdefault((r["config"], r["method"]), {}).setdefault(r["field"], []).append(r[key])
    return {k: {f: float(np.mean(v)) for f, v in d.items()} for k, d in acc.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--corrected", action="store_true")
    ap.add_argument("--metric", default=None, help="psnr, psnr_corrected or ssim")
    args = ap.parse_args()
    key = args.metric or ("psnr_corrected" if args.corrected else "psnr")
    rows = read_results(REPO / "results" / "baseline_test.csv")
    pf = per_field(rows, key)
    counts = {}
    for r in rows:
        counts.setdefault((r["config"], r["field"]), {}).setdefault(r["method"], 0)
        counts[(r["config"], r["field"])][r["method"]] += 1
    uneven = sorted({c for (c, _), per in counts.items() if len(set(per.values())) > 1})
    if uneven:
        print(f"WARNING: methods were scored on different numbers of frames in {uneven}; "
              "rerun them with the same --frames so the comparison is paired frame for frame")
    configs = sorted({r["config"] for r in rows})
    seeds = sorted({r["method"] for r in rows if r["method"].startswith("N2N_s")})
    others = [m for m in ("noisy", "NLM", "BM3D") if any((c, m) in pf for c in configs)]

    def n2n(config):
        """Per-field N2N score averaged over seeds, and the seeds' overall means."""
        fields = sorted(set.intersection(*(set(pf[(config, s)]) for s in seeds)))
        avg = {f: float(np.mean([pf[(config, s)][f] for s in seeds])) for f in fields}
        return avg, [np.mean(list(pf[(config, s)].values())) for s in seeds]

    unit = "" if key == "ssim" else " (dB)"
    print(f"\n{key}{unit} on test fields 17-20, mean ± sd over fields"
          + (f"; Noise2Noise averaged over {len(seeds)} seed(s)" if seeds else ""))
    head = others + (["N2N", "N2N − BM3D", "NLM − BM3D", "N2N seed spread"] if seeds else ["NLM − BM3D"])
    print("| configuration | " + " | ".join(head) + " |")
    print("|---|" + "---|" * len(head))
    pooled = {m: [] for m in others + ["N2N"]}
    pooled_diff = {"N2N": [], "NLM": []}
    for config in configs:
        cells, cols = [], {m: pf.get((config, m), {}) for m in others}
        if seeds:
            cols["N2N"], seed_means = n2n(config)
        for m, vals in cols.items():
            mean, sd = metrics.mean_std(list(vals.values()))
            cells.append(f"{mean:.2f} ± {sd:.2f}" if key != "ssim" else f"{mean:.3f} ± {sd:.3f}")
            pooled[m] += list(vals.values())
        bm = cols.get("BM3D", {})
        for m in (["N2N", "NLM"] if seeds else ["NLM"]):
            common = sorted(set(bm) & set(cols.get(m, {})))
            d = [cols[m][f] - bm[f] for f in common]
            pooled_diff[m] += d
            dm, dsd = metrics.mean_std(d) if d else (np.nan, np.nan)
            fmt = ".3f" if key == "ssim" else ".2f"
            cells.append(f"{dm:+{fmt}} ± {dsd:{fmt}}" if d else "")
        if seeds:
            cells.append(f"{np.std(seed_means, ddof=1):.2f}" if len(seeds) > 1 else "one seed")
        print(f"| {config} | " + " | ".join(cells) + " |")

    cells = []
    for m in others + (["N2N"] if seeds else []):
        mean, sd = metrics.mean_std(pooled[m])
        cells.append(f"**{mean:.2f}** ± {sd:.2f}" if key != "ssim" else f"**{mean:.3f}** ± {sd:.3f}")
    for m in (["N2N", "NLM"] if seeds else ["NLM"]):
        d = pooled_diff[m]
        if d:
            lo, hi = metrics.bootstrap_ci(d)
            fmt = ".3f" if key == "ssim" else ".2f"
            cells.append(f"**{np.mean(d):+{fmt}}** [{lo:+{fmt}}, {hi:+{fmt}}]")
        else:
            cells.append("")
    if seeds:
        cells.append("")
    print(f"| all {len(pooled_diff['NLM']) or len(pooled_diff['N2N'])} fields | " + " | ".join(cells) + " |")
    print("\nPooled differences: mean over fields with a bootstrap 95% interval in brackets.")


if __name__ == "__main__":
    main()
