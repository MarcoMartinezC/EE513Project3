"""
The classical baselines: BM3D and non-local means, both run in the Anscombe domain, where the noise
has standard deviation about 1 whatever the brightness, then mapped back with the unbiased inverse.

Because the transform fixes the noise level at 1, each method has one main knob to tune:
BM3D's assumed noise level (strength, near 1), and non-local means' filter strength h (with sigma
fixed at 1), plus its patch size. Both are tuned per configuration on the tuning fields.
"""

import bm3d as _bm3d
import numpy as np
from skimage.restoration import denoise_nl_means

from .noise import gat_forward, gat_inverse

BM3D_GRID = [{"strength": s} for s in (0.7, 0.85, 1.0, 1.15, 1.3, 1.5)]
# h was widened downward after the first run on the real data picked h = 0.6, the old grid's edge,
# in all five configurations. Patch sizes 5 and 7 scored within 0.2 dB of each other.
NLM_GRID = [{"h": h, "patch": p, "dist": 6} for p in (5, 7) for h in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)]


def bm3d_gat(y, model, strength=1.0):
    D = gat_forward(y, model)
    Dh = _bm3d.bm3d(D, sigma_psd=strength)
    return gat_inverse(Dh, model)


def nlm_gat(y, model, h=0.8, patch=5, dist=6):
    D = gat_forward(y, model)
    Dh = denoise_nl_means(D, h=h, sigma=1.0, patch_size=patch, patch_distance=dist, fast_mode=True)
    return gat_inverse(Dh, model)


METHODS = {"BM3D": (bm3d_gat, BM3D_GRID), "NLM": (nlm_gat, NLM_GRID)}
