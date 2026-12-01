"""
Tune BM3D and non-local means on the tuning fields, then score them on the test fields.

    python scripts/run_baselines.py --data path/to/dataset
    python scripts/run_baselines.py --data path/to/dataset --configs Confocal_FISH --frames 1   # quick

Step 1, tuning (fields 15 and 16 only): every setting in each method's grid is scored on the first
--tune-frames frames of each tuning field, and the setting with the best mean PSNR is kept, per
configuration. Step 2, test (fields 17 to 20): the noisy frame and both tuned methods are scored on
the first --frames frames of each test field. Each frame k is scored against the mean of the other
frames of its field, leaving out pixels saturated in any frame.

Needs results/noise_models.json from scripts/fit_noise_model.py.
Updates results/tuning.csv, results/tuned_params.json and results/baseline_test.csv, replacing only
the configurations and methods it reran.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fmd_denoise import data, metrics
from fmd_denoise.baselines import METHODS
from fmd_denoise.noise import load_models

REPO = Path(__file__).resolve().parents[1]


def frames_of(root, config, field, split, n):
    """The first n frames of a field of the given split, each with its leave-one-out reference."""
    data.require_split(field, split)
    stack = data.load_stack(root, config, field)
    mask = ~data.saturated_mask(stack)
    for k in range(min(n, len(stack))):
        yield k, data.signal(stack[k]), data.loo_reference(stack, k), mask, len(stack) - 1


def tune(root, config, model, method, tune_frames, writer):
    fn, grid = METHODS[method]
    best, best_score = None, -np.inf
    for params in grid:
        scores = [metrics.psnr(ref, fn(y, model, **params), mask)
                  for f in data.TUNE_FIELDS
                  for _, y, ref, mask, _ in frames_of(root, config, f, "tune", tune_frames)]
        score = float(np.mean(scores))
        writer.writerow([config, method, json.dumps(params), f"{score:.3f}"])
        print(f"    {method:4s} {json.dumps(params):40s} {score:7.3f} dB")
        if score > best_score:
            best, best_score = params, score
    for key in best:
        values = sorted({p[key] for p in grid})
        if len(values) > 1 and best[key] in (values[0], values[-1]):
            print(f"    WARNING: {method} {key} = {best[key]} is at the edge of its grid {values}; "
                  f"widen the grid in fmd_denoise/baselines.py and rerun")
    return best, best_score


ORDER = ["noisy", "NLM", "BM3D"]


def summarize(rows):
    """Per configuration: each method's PSNR averaged over frames within a field, then mean ± sd
    over fields; the paired difference NLM - BM3D on the same fields; and the spread of BM3D's
    score over the frames of a field, averaged over fields."""
    print("\nTest fields 17-20, PSNR (dB) against the leave-one-out reference, mean ± sd over fields")
    methods = sorted({r["method"] for r in rows}, key=lambda m: (ORDER.index(m) if m in ORDER else 1.5, m))
    print("| configuration | " + " | ".join(methods) + " | NLM − BM3D | spread over frames |")
    print("|---|" + "---|" * (len(methods) + 2))
    for config in sorted({r["config"] for r in rows}):
        per_field = {m: {} for m in methods}
        for r in rows:
            if r["config"] == config:
                per_field[r["method"]].setdefault(r["field"], []).append(r["psnr"])
        cells = []
        for m in methods:
            mean, sd = metrics.mean_std([np.mean(v) for v in per_field[m].values()]) if per_field[m] else (np.nan, np.nan)
            cells.append(f"{mean:.2f} ± {sd:.2f}")
        bm, nl = per_field.get("BM3D", {}), per_field.get("NLM", {})
        common = sorted(set(bm) & set(nl))
        if common:
            d_mean, d_sd = metrics.mean_std([np.mean(nl[f]) - np.mean(bm[f]) for f in common])
            cells.append(f"{d_mean:+.2f} ± {d_sd:.2f}")
        else:
            cells.append("")
        draw_sd = [np.std(v, ddof=1) for v in bm.values() if len(v) > 1]
        cells.append(f"{np.mean(draw_sd):.2f}" if draw_sd else "")
        print(f"| {config} | " + " | ".join(cells) + " |")


def merge_csv(path, header, new_rows, replaced):
    """Rows already in path whose (config, method) was not rerun, then the new rows. So a rerun of
    one method or one configuration keeps every other result."""
    kept = []
    if path.exists():
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                if (r["config"], r["method"]) not in replaced:
                    kept.append([r[h] for h in header])
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(kept + new_rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", help="the dataset folder (or set FMD_ROOT)")
    ap.add_argument("--configs", nargs="*", default=data.CONFIGS)
    ap.add_argument("--methods", nargs="*", default=list(METHODS))
    ap.add_argument("--tune-frames", type=int, default=2)
    ap.add_argument("--frames", type=int, default=5, help="test frames scored per test field")
    args = ap.parse_args()
    root = data.data_root(args.data)
    results = REPO / "results"
    models_path = results / "noise_models.json"
    if not models_path.exists():
        raise SystemExit("run scripts/fit_noise_model.py first")
    models = load_models(models_path)
    replaced = {(c, m) for c in args.configs for m in args.methods + ["noisy"]}

    params_path = results / "tuned_params.json"
    tuned = json.loads(params_path.read_text()) if params_path.exists() else {}
    tuning_rows = []

    class Rows:                                  # tune() writes through a csv-writer-like object
        def writerow(self, row):
            tuning_rows.append(row)

    for config in args.configs:
        print(f"tuning {config} on fields {data.TUNE_FIELDS}")
        tuned.setdefault(config, {})
        for method in args.methods:
            params, score = tune(root, config, models[config], method, args.tune_frames, Rows())
            tuned[config][method] = params
            print(f"  -> {method}: {params} ({score:.2f} dB on the tuning fields)")
    params_path.write_text(json.dumps(tuned, indent=2))
    merge_csv(results / "tuning.csv", ["config", "method", "params", "mean_psnr_tune"], tuning_rows, replaced)

    test_rows = []
    for config in args.configs:
        model = models[config]
        for f in data.TEST_FIELDS:
            print(f"testing {config} field {f}")
            for k, y, ref, mask, n_other in frames_of(root, config, f, "test", args.frames):
                outs = {"noisy": (y, 0.0, {})}
                for method in args.methods:
                    fn, _ = METHODS[method]
                    params = tuned[config][method]
                    t0 = time.perf_counter()
                    est = fn(y, model, **params)
                    outs[method] = (est, time.perf_counter() - t0, params)
                for method, (est, sec, params) in outs.items():
                    p, s = metrics.psnr(ref, est, mask), metrics.ssim(ref, est, mask)
                    pc = metrics.psnr_corrected(ref, est, model, n_other, mask)
                    test_rows.append([config, f, k, method, json.dumps(params), f"{p:.4f}", f"{pc:.4f}",
                                      f"{s:.4f}", f"{sec:.3f}"])
    header = ["config", "field", "frame", "method", "params", "psnr", "psnr_corrected", "ssim", "seconds"]
    merge_csv(results / "baseline_test.csv", header, test_rows, replaced)

    with open(results / "baseline_test.csv", newline="") as fh:
        rows = [{"config": r["config"], "field": int(r["field"]), "method": r["method"], "psnr": float(r["psnr"])}
                for r in csv.DictReader(fh)]
    summarize(rows)
    print("\nupdated results/tuning.csv, results/tuned_params.json, results/baseline_test.csv "
          f"(replaced {sorted({m for _, m in replaced})} for {args.configs}, kept everything else)")


if __name__ == "__main__":
    main()
