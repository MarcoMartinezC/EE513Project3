"""
Score trained Noise2Noise models on the test fields, exactly as the baselines were scored, and add
their rows to results/baseline_test.csv.

    python scripts/evaluate_n2n.py --data path/to/dataset --seeds 1 2 3

Each seed is its own method, N2N_s<seed>, so the spread over seeds stays visible; scripts/report.py
averages them. Same test fields (17 to 20), same first --frames frames, same leave-one-out references
and saturation masks as scripts/run_baselines.py.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fmd_denoise import data, metrics
from fmd_denoise.evaluation import RESULTS_HEADER, frames_of, merge_csv
from fmd_denoise.n2n import SmallUNet, denoise, pick_device
from fmd_denoise.noise import load_models

REPO = Path(__file__).resolve().parents[1]


def load(seed, device):
    path = REPO / "models" / f"n2n_seed{seed}.pt"
    if not path.exists():
        raise SystemExit(f"no {path.relative_to(REPO)}: train it with scripts/train_n2n.py --seed {seed}")
    saved = torch.load(path, map_location=device, weights_only=False)        # our own files
    model = SmallUNet().to(device)
    model.load_state_dict(saved["state"])
    return model, saved


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", help="the dataset folder (or set FMD_ROOT)")
    ap.add_argument("--configs", nargs="*", default=data.CONFIGS)
    ap.add_argument("--seeds", nargs="*", type=int, default=[1])
    ap.add_argument("--frames", type=int, default=5, help="test frames scored per test field")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    root = data.data_root(args.data)
    device = pick_device(args.device)
    models = load_models(REPO / "results" / "noise_models.json")     # only for the corrected PSNR

    rows, replaced = [], set()
    for seed in args.seeds:
        model, saved = load(seed, device)
        method = f"N2N_s{seed}"
        params = json.dumps({"seed": seed, "step": saved["step"], "steps": saved["args"]["steps"]})
        print(f"{method}: weights from step {saved['step']} ({saved['val_psnr']:.2f} dB on the tuning fields)")
        for config in args.configs:
            replaced.add((config, method))
            for f in data.TEST_FIELDS:
                for k, y, ref, mask, n_other in frames_of(root, config, f, "test", args.frames):
                    if device == "mps":
                        torch.mps.synchronize()
                    t0 = time.perf_counter()
                    est = denoise(model, y, device)
                    sec = time.perf_counter() - t0
                    rows.append([config, f, k, method, params,
                                 f"{metrics.psnr(ref, est, mask):.4f}",
                                 f"{metrics.psnr_corrected(ref, est, models[config], n_other, mask):.4f}",
                                 f"{metrics.ssim(ref, est, mask):.4f}", f"{sec:.3f}"])
            print(f"  {config} scored")
    merge_csv(REPO / "results" / "baseline_test.csv", RESULTS_HEADER, rows, replaced)
    print("updated results/baseline_test.csv; run scripts/report.py for the table")


if __name__ == "__main__":
    main()
