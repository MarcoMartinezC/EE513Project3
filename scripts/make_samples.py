"""
Copy the sample data the repository commits, so denoise_fmd.py runs right after cloning.

    python scripts/make_samples.py --data path/to/dataset

For each configuration: frame 0 of test field 19 (the paper's standard test field) as
samples/raw/<config>_f19.png, unchanged, and its reference, the mean of the other 49 frames in raw DN,
as samples/reference/<config>_f19.npy (float16: 0.5 MB, ample precision for PSNR). About 3.5 MB in all.
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fmd_denoise import data

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", help="the dataset folder (or set FMD_ROOT)")
    ap.add_argument("--configs", nargs="*", default=data.CONFIGS)
    ap.add_argument("--field", type=int, default=19)
    args = ap.parse_args()
    root = data.data_root(args.data)
    data.require_split(args.field, "test")
    (REPO / "samples" / "raw").mkdir(parents=True, exist_ok=True)
    (REPO / "samples" / "reference").mkdir(parents=True, exist_ok=True)
    for config in args.configs:
        name = f"{config}_f{args.field}"
        shutil.copyfile(data.frame_paths(root, config, args.field)[0], REPO / "samples" / "raw" / f"{name}.png")
        ref = data.loo_reference(data.load_stack(root, config, args.field), 0) + data.BLACK
        np.save(REPO / "samples" / "reference" / f"{name}.npy", ref.astype(np.float16))
        print(f"  {name}")
    print("wrote samples/raw and samples/reference")


if __name__ == "__main__":
    main()
