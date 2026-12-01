"""
Check the bit depth and clipping of the FMD raw frames, per configuration.

    python check_fmd_clipping.py path/to/dataset            # every configuration found
    python check_fmd_clipping.py path/to/dataset --fov 19   # one field of view only

Expects the download script's layout: <root>/<configuration>/raw/<field>/<frame>.png
(e.g. dataset/Confocal_BPAE_B/raw/19/...). Prints the stored type, the range of values
actually used, how many distinct levels appear, and the percentage of pixels at 0 and at
the type's maximum, overall and for the worst field.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

EXTS = {".png", ".tif", ".tiff"}


def read(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)     # UNCHANGED keeps 16-bit files 16-bit
    if img is None:
        raise IOError(f"could not read {path}")
    if img.ndim == 3:                                      # a gray image saved as 3 equal channels
        if not (np.array_equal(img[..., 0], img[..., 1]) and np.array_equal(img[..., 0], img[..., 2])):
            print(f"  note: {path.name} has 3 different channels; using the first")
        img = img[..., 0]
    return img


def check(config_dir, fov=None):
    fields = sorted((f for f in (config_dir / "raw").iterdir() if f.is_dir()),   # skips desktop.ini
                    key=lambda p: (len(p.name), p.name))
    if fov is not None:
        fields = [f for f in fields if f.name == str(fov)]
    dtypes, shapes, lo, hi = set(), set(), np.inf, -np.inf
    levels = None
    n_pix = n_zero = n_top = 0
    per_field = []
    for field in fields:
        files = sorted(p for p in field.iterdir() if p.suffix.lower() in EXTS)
        if not files:
            continue
        fz = ft = fn = 0
        for p in files:
            img = read(p)
            dtypes.add(str(img.dtype)); shapes.add(img.shape)
            top = np.iinfo(img.dtype).max if np.issubdtype(img.dtype, np.integer) else 1.0
            lo, hi = min(lo, img.min()), max(hi, img.max())
            if np.issubdtype(img.dtype, np.integer) and img.dtype.itemsize <= 2:
                counts = np.bincount(img.ravel(), minlength=top + 1)
                levels = counts if levels is None else levels + counts
            fz += np.count_nonzero(img == 0); ft += np.count_nonzero(img == top); fn += img.size
        per_field.append((field.name, len(files), 100 * fz / fn, 100 * ft / fn))
        n_zero += fz; n_top += ft; n_pix += fn
    if not per_field:
        print(f"\n{config_dir.name}: no image files found under raw/")
        return
    print(f"\n{config_dir.name}")
    print(f"  frames: {sum(f[1] for f in per_field)} in {len(per_field)} fields; type {dtypes}; shape {shapes}")
    print(f"  values used: {lo} to {hi}")
    if levels is not None:
        used = np.flatnonzero(levels)
        steps = np.diff(used)
        print(f"  distinct levels: {used.size}; most common step between levels: {np.bincount(steps).argmax() if steps.size else '-'}")
        lowest = used[:3]                                  # a floor above 0 can clip too
        print("  at the lowest values: " + ", ".join(f"{v}: {100 * levels[v] / n_pix:.3f}%" for v in lowest))
    print(f"  at 0: {100 * n_zero / n_pix:.3f}%   at type max: {100 * n_top / n_pix:.3f}%")
    worst0 = max(per_field, key=lambda f: f[2]); worst1 = max(per_field, key=lambda f: f[3])
    print(f"  worst field at 0: {worst0[0]} ({worst0[2]:.3f}%);  worst field at max: {worst1[0]} ({worst1[3]:.3f}%)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, help="the dataset folder holding Confocal_BPAE_B and the rest")
    ap.add_argument("--fov", type=int, default=None, help="check one field of view only")
    args = ap.parse_args()
    print(f"checking {args.root.resolve()}", flush=True)
    configs = sorted(d for d in args.root.iterdir() if (d / "raw").is_dir())
    if not configs:
        sys.exit(f"no <configuration>/raw folders under {args.root}; check the path")
    for d in configs:
        check(d, args.fov)


if __name__ == "__main__":
    main()
