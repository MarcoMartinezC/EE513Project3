"""
Scores against a reference, in black-subtracted DN. PSNR uses a peak of 255 DN, the full 8-bit
range, so it equals the PSNR of images scaled to [0, 1]. Pixels saturated in any frame of the field
are left out of every score, because their true value is unknown in the reference too.
"""

import numpy as np
from skimage.metrics import structural_similarity

from .data import BLACK, WHITE

PEAK = float(WHITE)


def clip_valid(x):
    """Clip an estimate to the values a pixel can hold, black-subtracted."""
    return np.clip(x, -BLACK, WHITE - BLACK)


def psnr(ref, est, mask=None):
    err = (clip_valid(est).astype(np.float64) - ref) ** 2
    mse = err[mask].mean() if mask is not None else err.mean()
    return float(10 * np.log10(PEAK ** 2 / mse))


def psnr_corrected(ref, est, model, n_other, mask=None):
    """PSNR with the reference's own noise taken out. The reference is a mean of n_other frames, so
    its noise has variance model.variance(true value) / n_other, independent of the estimate's error,
    and it adds to the measured squared error. Subtracting its predicted mean recovers the error
    against the (unknown) clean image. Checked on synthetic data with a known clean image."""
    err = (clip_valid(est).astype(np.float64) - ref) ** 2
    ref_var = model.variance(np.maximum(ref, 0)) / n_other
    if mask is not None:
        err, ref_var = err[mask], ref_var[mask]
    mse = max(err.mean() - ref_var.mean(), 1e-12)
    return float(10 * np.log10(PEAK ** 2 / mse))


def ssim(ref, est, mask=None):
    _, smap = structural_similarity(ref.astype(np.float64), clip_valid(est).astype(np.float64),
                                    data_range=PEAK, gaussian_weights=True, sigma=1.5,
                                    use_sample_covariance=False, full=True)
    return float(smap[mask].mean() if mask is not None else smap.mean())


def mean_std(values):
    v = np.asarray(values, float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else float("nan")


def bootstrap_ci(values, n=10000, level=0.95, seed=0):
    """Percentile bootstrap interval for the mean of per-field values."""
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = rng.choice(v, (n, len(v)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(lo), float(hi)
