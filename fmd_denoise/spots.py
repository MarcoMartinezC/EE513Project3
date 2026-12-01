"""
Spot detection, the measurement a fluorescence user makes on these images: count the puncta and
read their brightness. A denoiser that wins on PSNR but loses dim spots or invents new ones fails
that measurement, so every method is scored on it.

The detector is fixed and the same for every image: a Laplacian of Gaussian at one scale (sigma,
matched to features a few pixels across), whose local maxima above a threshold T are spots.

A reference spot must be real, not leftover noise in the reference: it counts only if it is also
detected in both of two independent half-references (the other frames split in two). T is k times
the robust standard deviation of the reference's LoG response, with k chosen per configuration on
the tuning fields as the smallest value at which the two half-references agree (F1 >= 0.9); then
frozen. A method's spots are the detections in its output, matched to reference spots within
`radius` pixels, each used once.

The first version took k = 5 for every configuration. On the real data that put T near the
reference's own noise in mostly dark images, so hundreds of "reference spots" per frame were noise
and texture no method could recover. The split-half rule replaced it.
"""

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

SIGMA = 1.5          # LoG scale, pixels
RADIUS = 2.0         # a detection within this many pixels of a reference spot matches it
BORDER = 4           # ignore detections this close to the edge


def log_response(img, sigma=SIGMA):
    """Scale-normalized, sign-flipped LoG: bright blobs of about sigma give strong positive peaks."""
    return -(sigma ** 2) * ndi.gaussian_laplace(np.asarray(img, np.float32), sigma)


def robust_sd(x):
    x = np.asarray(x, np.float64).ravel()
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def threshold_from(references, k=5.0, sigma=SIGMA):
    """k times the robust standard deviation of the LoG response, pooled over reference images."""
    return k * robust_sd(np.concatenate([log_response(r, sigma).ravel() for r in references]))


K_GRID = (3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30)


def f1(a_pts, b_pts, radius=RADIUS):
    """Agreement between two point sets: 2 * matches / (len(a) + len(b))."""
    if len(a_pts) + len(b_pts) == 0:
        return 1.0
    ma, _ = match(a_pts, b_pts, radius)
    return 2 * len(ma) / (len(a_pts) + len(b_pts))


def choose_k(references, halves, target=0.9, grid=K_GRID, mask=None, sigma=SIGMA):
    """Smallest k whose detections in the two half-references agree with F1 >= target, averaged
    over the given (tuning) frames. Returns k, T, and the F1 and spot count at each k tried."""
    sd = robust_sd(np.concatenate([log_response(r, sigma).ravel() for r in references]))
    tried = []
    for k in grid:
        T = k * sd
        scores = [f1(detect(a, T), detect(b, T)) for a, b in halves]
        counts = [len(stable_points(detect(r, T), detect(a, T), detect(b, T)))
                  for r, (a, b) in zip(references, halves)]
        tried.append({"k": k, "T": T, "f1": float(np.mean(scores)), "spots": float(np.mean(counts))})
        if np.mean(scores) >= target:
            return k, T, tried
    return grid[-1], grid[-1] * sd, tried


def stable_points(ref_pts, a_pts, b_pts, radius=RADIUS):
    """Reference detections also found in both half-references."""
    if len(ref_pts) == 0:
        return ref_pts
    ma, _ = match(ref_pts, a_pts, radius)
    mb, _ = match(ref_pts, b_pts, radius)
    keep = np.intersect1d(ma, mb)
    return ref_pts[keep]


def detect(img, T, sigma=SIGMA, mask=None):
    """(row, col) of local maxima of the LoG response above T, at least BORDER from the edge,
    and inside mask if given (pixels never saturated)."""
    r = log_response(img, sigma)
    peaks = (r == ndi.maximum_filter(r, size=5)) & (r > T)
    peaks[:BORDER], peaks[-BORDER:], peaks[:, :BORDER], peaks[:, -BORDER:] = False, False, False, False
    if mask is not None:
        peaks &= mask
    return np.argwhere(peaks)


def match(ref_pts, det_pts, radius=RADIUS):
    """Greedy one-to-one matching, closest pairs first. Returns matched reference indices and
    matched detection indices."""
    if len(ref_pts) == 0 or len(det_pts) == 0:
        return np.array([], int), np.array([], int)
    pairs = cKDTree(ref_pts).query_ball_tree(cKDTree(det_pts), radius)
    cand = sorted((np.hypot(*(ref_pts[i] - det_pts[j])), i, j) for i, js in enumerate(pairs) for j in js)
    used_r, used_d, mr, md = set(), set(), [], []
    for _, i, j in cand:
        if i not in used_r and j not in used_d:
            used_r.add(i); used_d.add(j); mr.append(i); md.append(j)
    return np.array(mr, int), np.array(md, int)


def spot_sums(img, pts, half=1):
    """Summed signal in a (2*half+1)^2 window at each point: a spot's brightness."""
    if len(pts) == 0:
        return np.array([])
    p = np.pad(np.asarray(img, np.float64), half, mode="edge")
    k = 2 * half + 1
    return np.array([p[r:r + k, c:c + k].sum() for r, c in pts])


def score(output, ref_pts, ref_sums, T, mask=None, background=None):
    """Spot scores of one output against the reference spots.
    recall: fraction of reference spots found; false: detections with no reference spot, and how
    many of those sit in background, where nothing should be; brightness: median ratio of the
    output's summed signal to the reference's at the reference spots (below 1: spots dimmed)."""
    det = detect(output, T, mask=mask)
    mr, md = match(ref_pts, det)
    unmatched = np.setdiff1d(np.arange(len(det)), md)
    false_bg = int(background[tuple(det[unmatched].T)].sum()) if background is not None and len(unmatched) else 0
    bright = spot_sums(output, ref_pts)
    ok = ref_sums > 0
    return {
        "n_ref": len(ref_pts), "n_det": len(det),
        "recall": len(mr) / len(ref_pts) if len(ref_pts) else np.nan,
        "false": len(unmatched), "false_background": false_bg,
        "brightness": float(np.median(bright[ok] / ref_sums[ok])) if ok.any() else np.nan,
    }, det, mr, unmatched


def background_mask(ref, level=1.0, margin=4):
    """Pixels whose reference is under `level` DN above black, at least `margin` pixels from
    anything brighter: regions with no fluorescence, where the right output is flat."""
    return ndi.binary_erosion(ref < level, structure=np.ones((3, 3), bool), iterations=margin)
