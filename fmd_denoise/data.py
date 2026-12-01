"""
Loading the FMD confocal data, the field splits, and the leave-one-out references.

The dataset (Zhang et al., CVPR 2019) is laid out as <root>/<configuration>/raw/<field>/<frame>.png:
50 raw 8-bit frames of 512 x 512 per field, 20 fields per configuration. Everything here works in
detector units (DN, 0 to 255) with the black level subtracted, as float32.

Measured on the download (scripts/check_clipping.py, 22 November 2026):
- no pixel is 0; 30 to 47 percent of all pixels in BPAE_B, BPAE_R and FISH are exactly 3, the
  reading of a pixel that caught no photon, so the black level is 3 DN;
- under 0.04 percent of pixels are 255 in every field except Confocal_FISH field 9 (2.7 percent),
  which is left out of training.
"""

import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

CONFIGS = ["Confocal_BPAE_B", "Confocal_BPAE_G", "Confocal_BPAE_R", "Confocal_FISH", "Confocal_MICE"]

TRAIN_FIELDS = tuple(range(1, 15))       # the network trains here, and the noise model is fit here
TUNE_FIELDS = (15, 16)                   # every method's settings are chosen here
TEST_FIELDS = (17, 18, 19, 20)           # reported numbers only
EXCLUDE = {("Confocal_FISH", 9)}         # 2.7 percent of pixels saturated

BLACK = 3.0                              # DN read by a pixel that caught no photon
WHITE = 255                              # 8-bit saturation
EXTS = {".png", ".tif", ".tiff"}


def data_root(path=None):
    """The folder holding Confocal_BPAE_B and the rest: the argument, else $FMD_ROOT."""
    path = path or os.environ.get("FMD_ROOT")
    if not path:
        raise SystemExit("give the dataset folder with --data, or set FMD_ROOT")
    root = Path(path).expanduser()
    if not root.is_dir():
        raise SystemExit(f"{root} is not a folder")
    return root


def fields(split):
    """Field numbers for 'train', 'tune' or 'test'."""
    return {"train": TRAIN_FIELDS, "tune": TUNE_FIELDS, "test": TEST_FIELDS}[split]


def require_split(field, split):
    """Refuse a field outside the split a step is allowed to use, so tuning and training can never
    touch a test field. Called by every script before it loads a field."""
    if field not in fields(split):
        raise ValueError(f"field {field} is not a {split} field ({fields(split)})")
    return field


def frame_paths(root, config, field):
    folder = Path(root) / config / "raw" / str(field)
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTS)   # skips desktop.ini
    if not paths:
        raise FileNotFoundError(f"no frames in {folder}")
    return paths


@lru_cache(maxsize=8)
def load_stack(root, config, field):
    """All raw frames of one field as uint8, frames x height x width (13 MB for 50 frames)."""
    frames = []
    for p in frame_paths(root, config, field):
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise IOError(f"could not read {p}")
        frames.append(img if img.ndim == 2 else img[..., 0])
    stack = np.stack(frames)
    stack.setflags(write=False)          # cached: nobody may change it in place
    return stack


def signal(frames):
    """Raw DN to black-level-subtracted float32 DN."""
    return frames.astype(np.float32) - BLACK


def loo_reference(stack, k):
    """Mean of every frame except frame k, black-subtracted: a reference whose noise is
    independent of frame k. The paper's all-frame average contains 1/N of frame k's own noise."""
    n = len(stack)
    if n < 2:
        raise ValueError("need at least two frames")
    total = stack.sum(axis=0, dtype=np.float64)
    return ((total - stack[k]) / (n - 1)).astype(np.float32) - BLACK


def half_references(stack, k):
    """Two independent references for frame k: the means of two disjoint halves of the other
    frames (alternate frames, so slow fading affects both alike), black-subtracted. A feature
    present in both is in the sample, not in either half's leftover noise."""
    others = [i for i in range(len(stack)) if i != k]
    halves = others[0::2], others[1::2]
    return tuple(stack[list(h)].mean(axis=0, dtype=np.float64).astype(np.float32) - BLACK for h in halves)


def saturated_mask(stack):
    """True where any frame reached 255: the true value there is unknown, so scores skip it."""
    return (stack == WHITE).any(axis=0)
