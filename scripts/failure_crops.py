"""
Failure analysis: where is the network worst, measured against BM3D on the same frames?

    python scripts/failure_crops.py --data path/to/dataset

1. From results/baseline_test.csv, every test field's paired difference N2N − BM3D (N2N averaged
   over seeds and frames), sorted worst first. Fields where the network loses are listed.
2. The --cases worst fields are rerun on frame 0. Within each, the --crop x --crop window where the
   network's squared error exceeds BM3D's by the most (both against the leave-one-out reference) is
   shown at full resolution: reference, noisy, BM3D, N2N, and the difference of the two errors
   (red: the network is further from the reference; blue: BM3D is).

Writes figures/failure_crops.png and results/failure_fields.csv.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fmd_denoise import data, metrics
from fmd_denoise.baselines import METHODS
from fmd_denoise.evaluation import frames_of, read_results
from fmd_denoise.n2n import SmallUNet, denoise, pick_device
from fmd_denoise.noise import load_models

REPO = Path(__file__).resolve().parents[1]


def field_differences(rows):
    """[(config, field, N2N − BM3D in dB, BM3D, N2N)], worst first."""
    acc = {}
    for r in rows:
        key = (r["config"], r["field"])
        if r["method"] == "BM3D":
            acc.setdefault(key, {"b": [], "n": []})["b"].append(r["psnr"])
        elif r["method"].startswith("N2N_s"):
            acc.setdefault(key, {"b": [], "n": []})["n"].append(r["psnr"])
    out = [(c, f, np.mean(v["n"]) - np.mean(v["b"]), np.mean(v["b"]), np.mean(v["n"]))
           for (c, f), v in acc.items() if v["b"] and v["n"]]
    return sorted(out, key=lambda t: t[2])


def worst_window(err_n, err_b, mask, size):
    """Top-left corner of the size x size window where the network's error exceeds BM3D's most."""
    excess = np.where(mask, err_n - err_b, 0.0)
    local = uniform_filter(excess, size, mode="constant")
    h = size // 2
    local[:h], local[-h:], local[:, :h], local[:, -h:] = -np.inf, -np.inf, -np.inf, -np.inf
    r, c = np.unravel_index(np.argmax(local), local.shape)
    return r - h, c - h


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", help="the dataset folder (or set FMD_ROOT)")
    ap.add_argument("--cases", type=int, default=3)
    ap.add_argument("--crop", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1, help="which trained N2N model to show")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    root = data.data_root(args.data)
    device = pick_device(args.device)

    diffs = field_differences(read_results(REPO / "results" / "baseline_test.csv"))
    with open(REPO / "results" / "failure_fields.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "field", "n2n_minus_bm3d_db", "bm3d_db", "n2n_db"])
        w.writerows([c, f, f"{d:.3f}", f"{b:.3f}", f"{n:.3f}"] for c, f, d, b, n in diffs)
    losses = [t for t in diffs if t[2] < 0]
    print(f"Test fields where the network scores below BM3D: {len(losses)} of {len(diffs)}")
    for c, f, d, b, n in diffs[:max(len(losses), args.cases)]:
        print(f"  {c:16s} field {f}: N2N − BM3D = {d:+.2f} dB (BM3D {b:.2f}, N2N {n:.2f})")

    models = load_models(REPO / "results" / "noise_models.json")
    tuned = json.loads((REPO / "results" / "tuned_params.json").read_text())
    saved = torch.load(REPO / "models" / f"n2n_seed{args.seed}.pt", map_location=device, weights_only=False)
    net = SmallUNet().to(device)
    net.load_state_dict(saved["state"])

    cases = diffs[:args.cases]
    cols = ["reference", "noisy", "BM3D", "N2N", "N2N error − BM3D error"]
    fig, axes = plt.subplots(len(cases), len(cols), figsize=(2.3 * len(cols), 2.5 * len(cases)), squeeze=False)
    print(f"\nWorst {args.crop} x {args.crop} window in each case (frame 0, against the leave-one-out reference):")
    for row, (config, f, d, _, _) in zip(axes, cases):
        _, y, ref, mask, _ = next(frames_of(root, config, f, "test", 1))
        bm = METHODS["BM3D"][0](y, models[config], **tuned[config]["BM3D"])
        nn_ = denoise(net, y, device)
        err_b, err_n = (metrics.clip_valid(bm) - ref) ** 2, (metrics.clip_valid(nn_) - ref) ** 2
        r0, c0 = worst_window(err_n, err_b, mask, args.crop)
        sl = np.s_[r0:r0 + args.crop, c0:c0 + args.crop]
        crop_b = metrics.psnr(ref[sl], bm[sl], mask[sl])
        crop_n = metrics.psnr(ref[sl], nn_[sl], mask[sl])
        print(f"  {config} field {f}, rows {r0}-{r0 + args.crop}, cols {c0}-{c0 + args.crop}: "
              f"BM3D {crop_b:.2f} dB, N2N {crop_n:.2f} dB in the crop (field: N2N − BM3D {d:+.2f} dB)")
        vmax = np.percentile(ref[sl], 99.5)
        excess = (np.abs(nn_ - ref) - np.abs(bm - ref))[sl]
        lim = max(np.percentile(np.abs(excess), 99), 1e-6)
        for ax, name in zip(row, cols):
            if name == cols[-1]:
                ax.imshow(excess, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
            else:
                img = {"reference": ref, "noisy": y, "BM3D": bm, "N2N": nn_}[name]
                ax.imshow(img[sl], cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if row is axes[0]:
                ax.set_title(name, fontsize=9)
        row[0].set_ylabel(f"{config.replace('Confocal_', '')} field {f}\ncrop: BM3D {crop_b:.1f}, "
                          f"N2N {crop_n:.1f} dB", fontsize=8)
    fig.suptitle(f"Where the network does worst against BM3D: {args.crop} x {args.crop} crops at full "
                 f"resolution; last column red = network further from the reference", fontsize=9)
    fig.tight_layout()
    fig.savefig(REPO / "figures" / "failure_crops.png", dpi=130)
    print("\nwrote figures/failure_crops.png and results/failure_fields.csv")


if __name__ == "__main__":
    main()
