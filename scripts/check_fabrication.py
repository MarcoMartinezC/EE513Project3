"""
Does a denoiser erase spots, invent them, or dim them? Every method is checked on the test fields.

    python scripts/check_fabrication.py --data path/to/dataset

1. Spot detection (fmd_denoise/spots.py). A reference spot counts only if it also appears in two
   independent half-references, so leftover noise in the reference cannot make one. The detector
   threshold of each configuration is the lowest at which the half-references agree (F1 >= 0.9 on
   the tuning fields alone), written to results/spot_thresholds.json before any test field is loaded. On each test frame: the fraction of reference spots each method recovers, the
   spots it reports that the reference does not have (and how many of those sit in empty
   background), and the median brightness of the reference spots in its output relative to the
   reference.
2. Two noise draws (lecture 12). Frames 0 and 1 of a field are the same sample under independent
   noise, so where a method's two outputs disagree, its output depended on the noise: it guessed.
   Reported: the mean disagreement, and its rank correlation with the actual error. A method can
   also be wrong the same way twice (a lost spot is lost in both); spot recall covers that.
3. Known answer: background. Where the reference has no fluorescence, the right output is flat.
   Reported: the output's standard deviation and mean offset there, and the false spots there.
4. Figures: figures/spot_crops.png, the densest-spot crop of one test field per configuration
   (missed reference spots circled red, invented spots marked yellow), and figures/two_draw.png.

Writes results/spot_thresholds.json, results/spots.csv and results/two_draw.csv.
Needs results/noise_models.json, results/tuned_params.json and models/n2n_seed<seed>.pt.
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
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fmd_denoise import data, spots
from fmd_denoise.baselines import METHODS
from fmd_denoise.evaluation import frames_of
from fmd_denoise.n2n import SmallUNet, denoise, pick_device
from fmd_denoise.noise import load_models

REPO = Path(__file__).resolve().parents[1]
ORDER = ["noisy", "NLM", "BM3D", "N2N"]


def thresholds(root, configs, target):
    out = {}
    for config in configs:
        refs, halves = [], []
        for f in data.TUNE_FIELDS:
            data.require_split(f, "tune")
            stack = data.load_stack(root, config, f)
            for k in range(2):
                refs.append(data.loo_reference(stack, k))
                halves.append(data.half_references(stack, k))
        k, T, tried = spots.choose_k(refs, halves, target)
        out[config] = {"k": k, "T": T, "target_f1": target, "tried": tried}
        chosen = next(t for t in tried if t["k"] == k)
        flag = "" if chosen["f1"] >= target else "   WARNING: target not reached; largest k used"
        print(f"  {config:16s} k = {k:3g}  T = {T:7.3f}  half-reference F1 = {chosen['f1']:.2f}  "
              f"reproducible reference spots per tuning frame = {chosen['spots']:.0f}{flag}")
    return out


def densest_window(pts, shape, size):
    """Top-left corner of the size x size window holding the most points."""
    counts = np.zeros(shape)
    for r, c in pts:
        counts[r, c] += 1
    from scipy.ndimage import uniform_filter
    dens = uniform_filter(counts, size, mode="constant")
    r, c = np.unravel_index(np.argmax(dens), shape)
    r0 = int(np.clip(r - size // 2, 0, shape[0] - size))
    c0 = int(np.clip(c - size // 2, 0, shape[1] - size))
    return r0, c0


def summarize(rows, two):
    print("\nSpot detection on the test fields, pooled over fields and frames (mean ± sd over fields)")
    print("| method | spots recovered | false spots per frame | of those in background | "
          "spot brightness vs reference | background sd (DN) | background offset (DN) |")
    print("|---|---|---|---|---|---|---|")
    for m in ORDER:
        by_field = {}
        for r in rows:
            if r["method"] == m:
                by_field.setdefault((r["config"], r["field"]), []).append(r)
        def stat(key):
            """Mean over frames within a field, then mean and sd over fields; fields where the
            quantity is undefined (no background, no reference spots) are left out."""
            v = []
            for rs in by_field.values():
                vals = [r[key] for r in rs if not np.isnan(r[key])]
                if vals:
                    v.append(np.mean(vals))
            return (np.mean(v), np.std(v, ddof=1)) if len(v) > 1 else (np.nan, np.nan)
        cells = [f"{stat('recall')[0]:.3f} ± {stat('recall')[1]:.3f}",
                 f"{stat('false')[0]:.1f} ± {stat('false')[1]:.1f}",
                 f"{stat('false_background')[0]:.1f}",
                 f"{stat('brightness')[0]:.3f} ± {stat('brightness')[1]:.3f}",
                 f"{stat('bg_sd')[0]:.2f}", f"{stat('bg_offset')[0]:+.2f}"]
        print(f"| {m} | " + " | ".join(cells) + " |")
    print("The noisy input's recovery is inflated by its many false spots: read the two columns together.")
    print("\nPer configuration: spots recovered / false spots per frame")
    configs = sorted({r["config"] for r in rows})
    print("| configuration | reference spots per frame | " + " | ".join(ORDER) + " |")
    print("|---|---|" + "---|" * len(ORDER))
    for c in configs:
        n_ref = np.mean([r["n_ref"] for r in rows if r["config"] == c and r["method"] == "noisy"])
        cells = []
        for m in ORDER:
            rs = [r for r in rows if r["config"] == c and r["method"] == m]
            cells.append(f"{np.nanmean([r['recall'] for r in rs]):.3f} / {np.mean([r['false'] for r in rs]):.1f}")
        print(f"| {c} | {n_ref:.0f} | " + " | ".join(cells) + " |")
    print("\nTwo noise draws: mean |output(frame 0) - output(frame 1)| and its rank correlation with |error|")
    print("| method | disagreement (DN) | correlation with error |")
    print("|---|---|---|")
    for m in ORDER[1:]:
        rs = [t for t in two if t["method"] == m]
        print(f"| {m} | {np.mean([t['disagreement'] for t in rs]):.2f} | "
              f"{np.mean([t['spearman'] for t in rs]):.2f} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", help="the dataset folder (or set FMD_ROOT)")
    ap.add_argument("--configs", nargs="*", default=data.CONFIGS)
    ap.add_argument("--seed", type=int, default=1, help="which trained N2N model")
    ap.add_argument("--frames", type=int, default=2, help="test frames per field (at least 2)")
    ap.add_argument("--target-f1", type=float, default=0.9,
                    help="half-reference agreement the detector threshold must reach on the tuning fields")
    ap.add_argument("--crop", type=int, default=64)
    ap.add_argument("--two-draw-config", default="Confocal_MICE")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if args.frames < 2:
        raise SystemExit("--frames must be at least 2 for the two-draw check")
    root = data.data_root(args.data)
    device = pick_device(args.device)
    models = load_models(REPO / "results" / "noise_models.json")
    tuned = json.loads((REPO / "results" / "tuned_params.json").read_text())
    saved = torch.load(REPO / "models" / f"n2n_seed{args.seed}.pt", map_location=device, weights_only=False)
    net = SmallUNet().to(device)
    net.load_state_dict(saved["state"])

    print("detector thresholds, from the tuning fields only:")
    T = thresholds(root, args.configs, args.target_f1)
    (REPO / "results" / "spot_thresholds.json").write_text(json.dumps(T, indent=2))

    rows, two, crops, draw_example = [], [], {}, None
    for config in args.configs:
        model, thr = models[config], T[config]["T"]
        best = None
        for f in data.TEST_FIELDS:
            outs_by_frame = []
            stack = data.load_stack(root, config, f)
            for k, y, ref, mask, _ in frames_of(root, config, f, "test", args.frames):
                half_a, half_b = data.half_references(stack, k)
                ref_pts = spots.stable_points(spots.detect(ref, thr, mask=mask),
                                              spots.detect(half_a, thr, mask=mask),
                                              spots.detect(half_b, thr, mask=mask))
                ref_sums = spots.spot_sums(ref, ref_pts)
                bg = spots.background_mask(ref) & mask
                outs = {"noisy": y}
                for m in ("NLM", "BM3D"):
                    outs[m] = METHODS[m][0](y, model, **tuned[config][m])
                outs["N2N"] = denoise(net, y, device)
                for m, est in outs.items():
                    s, det, mr, unmatched = spots.score(est, ref_pts, ref_sums, thr, mask, bg)
                    s.update(config=config, field=f, frame=k, method=m,
                             bg_sd=float(est[bg].std()) if bg.any() else np.nan,
                             bg_offset=float(est[bg].mean() - ref[bg].mean()) if bg.any() else np.nan)
                    rows.append(s)
                    if k == 0 and (best is None or len(ref_pts) > best["n"]) and m == "noisy":
                        best = {"n": len(ref_pts), "field": f, "ref": ref, "ref_pts": ref_pts, "outs": outs,
                                "thr": thr, "mask": mask}
                outs_by_frame.append((outs, ref, mask))
            (o0, ref0, mask0), (o1, _, _) = outs_by_frame[0], outs_by_frame[1]
            sample = np.random.default_rng(f).choice(int(mask0.sum()), min(20000, int(mask0.sum())), replace=False)
            for m in ("NLM", "BM3D", "N2N"):
                dis = np.abs(o0[m] - o1[m])[mask0]
                err = np.abs(o0[m] - ref0)[mask0]
                two.append({"config": config, "field": f, "method": m, "disagreement": float(dis.mean()),
                            "spearman": float(spearmanr(dis[sample], err[sample])[0])})
            if config == args.two_draw_config and draw_example is None:
                draw_example = (f, o0, o1, ref0)
            print(f"  {config} field {f} done")
        crops[config] = best

    with open(REPO / "results" / "spots.csv", "w", newline="") as fh:
        keys = ["config", "field", "frame", "method", "n_ref", "n_det", "recall", "false",
                "false_background", "brightness", "bg_sd", "bg_offset"]
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows({k: r[k] for k in keys} for r in rows)
    with open(REPO / "results" / "two_draw.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, ["config", "field", "method", "disagreement", "spearman"])
        w.writeheader()
        w.writerows(two)

    # Figure: densest-spot crop per configuration
    cols = ["reference"] + ORDER
    fig, axes = plt.subplots(len(crops), len(cols), figsize=(2.2 * len(cols), 2.3 * len(crops)), squeeze=False)
    for row, (config, b) in zip(axes, crops.items()):
        r0, c0 = densest_window(b["ref_pts"], b["ref"].shape, args.crop)
        sl = np.s_[r0:r0 + args.crop, c0:c0 + args.crop]
        vmax = np.percentile(b["ref"][sl], 99.5)
        for ax, name in zip(row, cols):
            img = b["ref"] if name == "reference" else b["outs"][name]
            ax.imshow(img[sl], cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if name not in ("reference", "noisy"):
                s, det, mr, unmatched = spots.score(img, b["ref_pts"], spots.spot_sums(b["ref"], b["ref_pts"]),
                                                    b["thr"], b["mask"])
                missed = np.setdiff1d(np.arange(len(b["ref_pts"])), mr)
                for pts, style in ((b["ref_pts"][missed], dict(s=60, facecolors="none", edgecolors="#e0393e")),
                                   (det[unmatched], dict(s=40, marker="+", c="#f5c518"))):
                    inside = [(r - r0, c - c0) for r, c in pts if r0 <= r < r0 + args.crop and c0 <= c < c0 + args.crop]
                    if inside:
                        ax.scatter([p[1] for p in inside], [p[0] for p in inside], lw=1.2, **style)
            if row is axes[0]:
                ax.set_title(name, fontsize=10)
        row[0].set_ylabel(f"{config.replace('Confocal_', '')}\nfield {b['field']}", fontsize=9)
    fig.suptitle("Densest-spot crop per configuration: red circle = reference spot missed, "
                 "yellow + = spot not in the reference", fontsize=9)
    fig.tight_layout()
    fig.savefig(REPO / "figures" / "spot_crops.png", dpi=130)
    plt.close(fig)

    # Figure: two noise draws
    if draw_example is not None:
        f, o0, o1, ref0 = draw_example
        fig, axes = plt.subplots(2, 4, figsize=(10, 5.2))
        vmax = np.percentile(ref0, 99.5)
        dmax = np.percentile(np.abs(o0["BM3D"] - ref0), 99.5)
        for row, m in zip(axes, ("BM3D", "N2N")):
            panels = [(o0[m], f"{m}, frame 0", vmax), (o1[m], f"{m}, frame 1", vmax),
                      (np.abs(o0[m] - o1[m]), "|frame 0 − frame 1|: guessed", dmax),
                      (np.abs(o0[m] - ref0), "|frame 0 − reference|: error", dmax)]
            for ax, (img, title, top) in zip(row, panels):
                ax.imshow(img, cmap="gray" if top == vmax else "magma", vmin=0, vmax=top)
                ax.set_title(title, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f"{args.two_draw_config} field {f}: two frames under independent noise", fontsize=10)
        fig.tight_layout()
        fig.savefig(REPO / "figures" / "two_draw.png", dpi=110)
        plt.close(fig)

    summarize(rows, two)
    print("\nwrote results/spot_thresholds.json, results/spots.csv, results/two_draw.csv, "
          "figures/spot_crops.png, figures/two_draw.png")


if __name__ == "__main__":
    main()
