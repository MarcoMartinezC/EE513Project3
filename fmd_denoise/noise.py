"""
The Poisson-Gaussian noise model and the generalized Anscombe transform (lecture 10).

A confocal pixel counts photons, so after the black level is removed a pixel with true value m DN has
variance  gain * m + read_var :  gain is DN per photon, read_var the detector's own variance in DN^2.
Both are fit per configuration from the 50 frames of each training field: every pixel gives one
(mean, variance) point, and the points should fall on a straight line.

The generalized Anscombe transform (GAT) turns that signal-dependent noise into noise of standard
deviation close to 1 everywhere, which is what BM3D and non-local means expect. The inverse is the
closed-form approximation to the exact unbiased inverse of Makitalo and Foi (IEEE TIP 2011, 2013):
inverting with the plain algebraic inverse instead biases dark regions.
"""

import json
from dataclasses import asdict, dataclass

import numpy as np

from .data import WHITE, BLACK


@dataclass
class NoiseModel:
    gain: float          # DN per photon
    read_var: float      # DN^2, the fitted intercept, floored at 0
    intercept: float = 0.0   # the fitted intercept as found, which can be negative (see fit_line)

    def variance(self, m):
        return self.gain * np.asarray(m) + self.read_var

    def to_json(self):
        return asdict(self)

    @classmethod
    def from_json(cls, d):
        return cls(gain=float(d["gain"]), read_var=float(d["read_var"]),
                   intercept=float(d.get("intercept", d["read_var"])))


def save_models(models, path):
    path.write_text(json.dumps({k: v.to_json() for k, v in models.items()}, indent=2))


def load_models(path):
    return {k: NoiseModel.from_json(v) for k, v in json.loads(path.read_text()).items()}


def pixel_moments(stack):
    """Per-pixel mean (black-subtracted, DN) and unbiased variance over the frames of one field,
    and a mask of pixels never saturated."""
    s = stack.astype(np.float32)
    mean = s.mean(axis=0) - BLACK
    var = s.var(axis=0, ddof=1)
    ok = ~(stack == WHITE).any(axis=0)
    return mean[ok], var[ok]


def binned(means, variances, lo=0.0, hi=None, n_bins=60, min_count=200):
    """Median variance in bins of mean, spaced evenly in sqrt(mean) so dark bins are not starved.
    Returns bin centers, median variances, and counts."""
    hi = hi if hi is not None else float(np.percentile(means, 99.9))
    edges = np.linspace(np.sqrt(max(lo, 0)), np.sqrt(hi), n_bins + 1) ** 2
    idx = np.digitize(means, edges) - 1
    centers, meds, counts = [], [], []
    for b in range(n_bins):
        sel = idx == b
        c = int(sel.sum())
        if c >= min_count:
            centers.append(float(np.median(means[sel])))
            meds.append(float(np.median(variances[sel])))
            counts.append(c)
    return np.array(centers), np.array(meds), np.array(counts)


def fit_line(centers, meds, counts, fit_from=5.0):
    """Least-squares line through the binned points with mean >= fit_from DN, each bin weighted
    by sqrt(count). Bins below fit_from sit near the black-level floor and are checked, not fit.

    The intercept is the read noise variance only if the black level is exactly right. A black level
    off by d DN shifts every mean by d, so the line's intercept becomes read_var - gain * d, which
    can be negative when read noise is small (a photon-counting detector's is). The raw intercept is
    kept for the report; the model uses max(intercept, 0), since a variance cannot be negative."""
    sel = centers >= fit_from
    if sel.sum() < 3:
        raise ValueError("too few bins above the floor to fit a line")
    w = np.sqrt(counts[sel])
    A = np.stack([centers[sel], np.ones(sel.sum())], 1) * w[:, None]
    (gain, read_var), *_ = np.linalg.lstsq(A, meds[sel] * w, rcond=None)
    return NoiseModel(gain=float(gain), read_var=float(max(read_var, 1e-6)), intercept=float(read_var))


def floor_ratio(centers, meds, model, below=5.0):
    """Observed over predicted variance for the bins near the floor. Well under 1 means noise
    just above the black level was cut off, so dark pixels' averages are biased upward."""
    sel = (centers < below) & (model.variance(centers) > 0.05)   # skip bins predicted near 0
    return {f"{c:.2f}": float(v / model.variance(c)) for c, v in zip(centers[sel], meds[sel])}


# --------------------------------------------------------------------------------------------
# Generalized Anscombe transform, in photon units after dividing by the gain
# --------------------------------------------------------------------------------------------

def gat_forward(y, model):
    """Black-subtracted DN to a domain where the noise standard deviation is about 1."""
    z = np.asarray(y, np.float32) / model.gain
    s2 = model.read_var / model.gain ** 2
    return 2.0 * np.sqrt(np.maximum(z + 3.0 / 8.0 + s2, 0.0))


def gat_inverse(D, model):
    """Closed-form approximation to the exact unbiased inverse (Makitalo and Foi): DN out."""
    D = np.maximum(np.asarray(D, np.float64), 0.8)          # the expansion diverges as D -> 0
    a = np.sqrt(1.5)
    z = 0.25 * D ** 2 + 0.25 * a / D - 11.0 / 8.0 / D ** 2 + 0.625 * a / D ** 3 - 0.125
    z -= model.read_var / model.gain ** 2
    return (np.maximum(z, 0.0) * model.gain).astype(np.float32)
