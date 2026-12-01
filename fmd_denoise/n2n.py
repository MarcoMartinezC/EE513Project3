"""
The Noise2Noise denoiser: lecture 11's small U-Net, trained to map one raw frame of a field to
another raw frame of the same field.

Why that works (Lehtinen et al., 2018; lecture 12): the two frames show the same sample with
independent, zero-mean noise. Squared error against a noisy target is minimized by the expected
target, which is the clean image, so the network learns to denoise without ever seeing a clean one.
Poisson noise qualifies: it depends on the signal but is independent between frames and averages to
the signal. Only training fields are sampled, and no averaged image is used anywhere in training.

Units: black-subtracted DN divided by SCALE, so the network sees values in about [0, 1].
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import data

SCALE = 255.0


def _block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True))


class SmallUNet(nn.Module):
    """Lecture 11's U-Net: two halvings, 32, 64 and 128 channels, skips by concatenation, and a
    residual output (the network predicts the noise and subtracts it)."""

    def __init__(self, c=32):
        super().__init__()
        self.enc1, self.enc2, self.mid = _block(1, c), _block(c, 2 * c), _block(2 * c, 4 * c)
        self.up2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, stride=2)
        self.dec2 = _block(4 * c, 2 * c)
        self.up1 = nn.ConvTranspose2d(2 * c, c, 2, stride=2)
        self.dec1 = _block(2 * c, c)
        self.out = nn.Conv2d(c, 1, 1)

    def forward(self, y):
        e1 = self.enc1(y)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        m = self.mid(F.max_pool2d(e2, 2))
        d2 = self.dec2(torch.cat([self.up2(m), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return y - self.out(d1)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def pick_device(name="auto"):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def denoise(model, y, device):
    """One black-subtracted DN image in, the denoised image out, in DN. The image is padded by
    reflection to a multiple of 4 (two halvings) and cropped back."""
    h, w = y.shape
    ph, pw = (-h) % 4, (-w) % 4
    x = np.pad(y / SCALE, ((0, ph), (0, pw)), mode="reflect").astype(np.float32)
    model.eval()
    with torch.no_grad():
        out = model(torch.from_numpy(x)[None, None].to(device))[0, 0].cpu().numpy()
    return out[:h, :w] * SCALE


class PairSampler:
    """Random training pairs: two different raw frames of one training field, the same crop of
    each, and the same flip and rotation. Every training field is held in memory as uint8
    (13 MB a field). A configuration is drawn first, then a field, so each configuration gets the
    same share of the batches whatever its number of usable fields."""

    def __init__(self, root, configs, fields=data.TRAIN_FIELDS):
        self.stacks = {}
        for config in configs:
            self.stacks[config] = []
            for f in fields:
                data.require_split(f, "train")
                if (config, f) in data.EXCLUDE:
                    continue
                self.stacks[config].append(np.asarray(data.load_stack(root, config, f)))
        self.configs = list(configs)

    def sample(self, batch, size, rng):
        x_in = np.empty((batch, 1, size, size), np.float32)
        x_tg = np.empty_like(x_in)
        for b in range(batch):
            fields = self.stacks[self.configs[rng.integers(len(self.configs))]]
            stack = fields[rng.integers(len(fields))]
            i, j = rng.choice(len(stack), 2, replace=False)
            r = rng.integers(stack.shape[1] - size + 1)
            c = rng.integers(stack.shape[2] - size + 1)
            a, t = stack[i, r:r + size, c:c + size], stack[j, r:r + size, c:c + size]
            k, flip = rng.integers(4), rng.random() < 0.5
            for src, dst in ((a, x_in), (t, x_tg)):
                p = np.rot90(src[:, ::-1] if flip else src, k)
                dst[b, 0] = (p.astype(np.float32) - data.BLACK) / SCALE
        return x_in, x_tg
