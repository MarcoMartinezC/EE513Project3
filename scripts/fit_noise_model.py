"""
Fit the Poisson-Gaussian noise model of each configuration from its training fields, and check two
things the model assumes: that noise just above the black level is not cut off, and that the sample
does not fade (bleach) over the 50 frames.

    python scripts/fit_noise_model.py --data path/to/dataset

Writes results/noise_models.json (used by every later step) and figures/noise_model.svg.
Training fields only (1 to 14, minus Confocal_FISH field 9).
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fmd_denoise import data
from fmd_denoise.noise import binned, fit_line, floor_ratio, pixel_moments, save_models

REPO = Path(__file__).resolve().parents[1]


def bleaching(stacks):
    """Percent change in mean brightness from the first frame to the last, from a straight-line fit
    to the per-frame mean, averaged over fields. Near 0 means the frames are interchangeable."""
    changes = []
    for s in stacks:
        per_frame = s.reshape(len(s), -1).astype(np.float64).mean(axis=1) - data.BLACK
        slope, intercept = np.polyfit(np.arange(len(s)), per_frame, 1)
        changes.append(100 * slope * (len(s) - 1) / per_frame.mean())
    return float(np.mean(changes)), float(np.std(changes, ddof=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", help="the dataset folder (or set FMD_ROOT)")
    ap.add_argument("--configs", nargs="*", default=data.CONFIGS)
    args = ap.parse_args()
    root = data.data_root(args.data)
    (REPO / "results").mkdir(exist_ok=True)
    (REPO / "figures").mkdir(exist_ok=True)

    models, fig_rows = {}, []
    print(f"{'configuration':18s} {'gain DN/photon':>15s} {'read sd DN':>11s} {'bleach % over stack':>21s}"
          f"   floor: observed/predicted variance")
    for config in args.configs:
        means, variances, stacks = [], [], []
        for f in data.TRAIN_FIELDS:
            data.require_split(f, "train")
            if (config, f) in data.EXCLUDE:
                continue
            stack = data.load_stack(root, config, f)
            m, v = pixel_moments(stack)
            means.append(m); variances.append(v); stacks.append(stack)
        m, v = np.concatenate(means), np.concatenate(variances)
        c, med, n = binned(m, v)
        model = fit_line(c, med, n)
        models[config] = model
        b_mean, b_sd = bleaching(stacks)
        floor = floor_ratio(c, med, model)
        floor_txt = ", ".join(f"{k} DN: {r:.2f}" for k, r in list(floor.items())[:4]) or "no bins below 5 DN"
        print(f"{config:18s} {model.gain:15.3f} {np.sqrt(model.read_var):11.2f} "
              f"{b_mean:+14.2f} ± {b_sd:4.2f}   {floor_txt}")
        fig_rows.append((config, c, med, model))

    save_models(models, REPO / "results" / "noise_models.json")

    fig, axes = plt.subplots(1, len(fig_rows), figsize=(3.2 * len(fig_rows), 3.2), squeeze=False)
    for ax, (config, c, med, model) in zip(axes[0], fig_rows):
        ax.plot(c, med, "o", ms=3, color="#008ac1", label="median over pixels")
        xs = np.linspace(0, c.max(), 100)
        ax.plot(xs, model.variance(xs), "-", color="#c2703d", lw=1.5,
                label=f"fit: {model.gain:.2f}·m + {model.read_var:.2f}")
        ax.axvspan(0, 5, color="#eee", zorder=0)
        ax.set_title(config.replace("Confocal_", ""), fontsize=10)
        ax.set_xlabel("pixel mean over frames (DN above black)", fontsize=8)
        ax.legend(fontsize=7, frameon=False)
    axes[0][0].set_ylabel("variance over frames (DN²)", fontsize=8)
    fig.tight_layout()
    fig.savefig(REPO / "figures" / "noise_model.svg")
    print(f"\nwrote results/noise_models.json and figures/noise_model.svg (gray band: below 5 DN, not fit)")


if __name__ == "__main__":
    main()
