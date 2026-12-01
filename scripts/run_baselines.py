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
Writes results/tuning.csv, results/tuned_params.json and results/baseline_test.csv.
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


def summarize(rows):
    """Per configuration: each method's PSNR averaged over frames within a field, then mean ± sd
    over fields; and each method's paired difference from BM3D."""
    print("\nTest fields 17-20, PSNR (dB) against the leave-one-out reference, mean ± sd over fields")
    methods = sorted({r["method"] for r in rows}, key=["noisy", "NLM", "BM3D"].index)
    print("| configuration | " + " | ".join(methods) + " | NLM − BM3D | spread over frames |")
    print("|---|" + "---|" * (len(methods) + 2))
    for config in sorted({r["config"] for r in rows}):
        per_field = {m: {} for m in methods}
        draw_sd = []
        for r in rows:
            if r["config"] == config:
                per_field[r["method"]].setdefault(r["field"], []).append(r["psnr"])
        for vals in per_field["BM3D"].values():
            if len(vals) > 1:
                draw_sd.append(np.std(vals, ddof=1))
        cells = []
        for m in methods:
            mean, sd = metrics.mean_std([np.mean(v) for v in per_field[m].values()])
            cells.append(f"{mean:.2f} ± {sd:.2f}")
        if "NLM" in per_field and "BM3D" in per_field:
            diff = [np.mean(per_field["NLM"][f]) - np.mean(per_field["BM3D"][f]) for f in per_field["BM3D"]]
            d_mean, d_sd = metrics.mean_std(diff)
            cells.append(f"{d_mean:+.2f} ± {d_sd:.2f}")
        else:
            cells.append("")
        cells.append(f"{np.mean(draw_sd):.2f}" if draw_sd else "")
        print(f"| {config} | " + " | ".join(cells) + " |")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", help="the dataset folder (or set FMD_ROOT)")
    ap.add_argument("--configs", nargs="*", default=data.CONFIGS)
    ap.add_argument("--methods", nargs="*", default=list(METHODS))
    ap.add_argument("--tune-frames", type=int, default=2)
    ap.add_argument("--frames", type=int, default=5, help="test frames scored per test field")
    args = ap.parse_args()
    root = data.data_root(args.data)
    models_path = REPO / "results" / "noise_models.json"
    if not models_path.exists():
        raise SystemExit("run scripts/fit_noise_model.py first")
    models = load_models(models_path)

    tuned = {}
    with open(REPO / "results" / "tuning.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "method", "params", "mean_psnr_tune"])
        for config in args.configs:
            print(f"tuning {config} on fields {data.TUNE_FIELDS}")
            tuned[config] = {}
            for method in args.methods:
                params, score = tune(root, config, models[config], method, args.tune_frames, w)
                tuned[config][method] = params
                print(f"  -> {method}: {params} ({score:.2f} dB on the tuning fields)")
    (REPO / "results" / "tuned_params.json").write_text(json.dumps(tuned, indent=2))

    rows = []
    with open(REPO / "results" / "baseline_test.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "field", "frame", "method", "params", "psnr", "psnr_corrected", "ssim", "seconds"])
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
                        w.writerow([config, f, k, method, json.dumps(params), f"{p:.4f}", f"{pc:.4f}",
                                    f"{s:.4f}", f"{sec:.3f}"])
                        rows.append({"config": config, "field": f, "method": method, "psnr": p})
    summarize(rows)
    print("\nwrote results/tuning.csv, results/tuned_params.json, results/baseline_test.csv")


if __name__ == "__main__":
    main()
