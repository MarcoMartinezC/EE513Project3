"""
A small synthetic dataset laid out like FMD, for tests and smoke runs: known clean images, a black
level of 3 DN, Poisson photon noise times a known gain plus Gaussian read noise, 8-bit clipping, and
stray desktop.ini files like the real download's.

    python tests/synthetic.py /tmp/fake_fmd --size 128 --frames 20
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

GAIN, READ_SD, BLACK = 4.0, 1.0, 3.0      # DN per photon, DN, DN


def clean_field(rng, size, n_spots=40):
    """Black background, a few broad blobs and many small bright spots (puncta), in DN above black."""
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    img = np.zeros((size, size), np.float32)
    for _ in range(4):
        cy, cx, r = rng.uniform(0, size, 2).tolist() + [rng.uniform(size / 10, size / 5)]
        img += 25 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r ** 2))
    for _ in range(n_spots):
        cy, cx = rng.uniform(4, size - 4, 2)
        img += rng.uniform(30, 150) * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 1.2 ** 2))
    return img


def noisy_frames(clean, n, rng):
    photons = rng.poisson(np.maximum(clean, 0) / GAIN, (n,) + clean.shape)
    dn = BLACK + GAIN * photons + READ_SD * rng.standard_normal((n,) + clean.shape)
    return np.clip(np.round(dn), 1, 255).astype(np.uint8)


def make(root, configs=("Confocal_BPAE_B", "Confocal_FISH"), n_fields=20, n_frames=20, size=128, seed=0):
    rng = np.random.default_rng(seed)
    root = Path(root)
    cleans = {}
    for config in configs:
        (root / config / "raw").mkdir(parents=True, exist_ok=True)
        (root / config / "raw" / "desktop.ini").write_text("[.ShellClassInfo]\n")
        for f in range(1, n_fields + 1):
            folder = root / config / "raw" / str(f)
            folder.mkdir(exist_ok=True)
            clean = clean_field(rng, size)
            cleans[(config, f)] = clean
            for k, frame in enumerate(noisy_frames(clean, n_frames, rng)):
                cv2.imwrite(str(folder / f"HV110_P05005100{k:02d}.png"), frame)
            (folder / "desktop.ini").write_text("")
    return cleans


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--frames", type=int, default=20)
    a = ap.parse_args()
    make(a.root, n_frames=a.frames, size=a.size)
    print(f"wrote a synthetic FMD-like dataset to {a.root}")
