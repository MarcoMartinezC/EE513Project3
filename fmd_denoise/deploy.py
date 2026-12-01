"""
Export the trained network to ONNX for the deployed tool, which runs it with onnxruntime alone.

The exported model takes raw detector values (DN, 0 to 255, as float32) and returns denoised DN:
the black level and the scaling the network was trained with are part of the model, so the tool
only pads the image to a multiple of 4 and crops back. Height and width are free, in steps of 4.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import data
from .n2n import SCALE


class RawToRaw(nn.Module):
    """The trained U-Net with its input and output scaling: raw DN in, denoised raw DN out."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, raw):
        x = (raw - data.BLACK) / SCALE
        return self.net(x) * SCALE + data.BLACK


def export(net, path, example_side=128):
    """Write a single self-contained .onnx file (weights inside, not in a side file)."""
    import onnx
    from torch.export import Dim

    model = RawToRaw(net.cpu().eval()).eval()
    example = torch.rand(1, 1, example_side, example_side) * 255
    quarter_h, quarter_w = Dim("quarter_h", min=2, max=2048), Dim("quarter_w", min=2, max=2048)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.onnx")
    torch.onnx.export(model, (example,), str(tmp), dynamo=True, verbose=False,
                      dynamic_shapes=({2: 4 * quarter_h, 3: 4 * quarter_w},))
    proto = onnx.load(str(tmp))                       # pulls in a side .data file if one was written
    onnx.save(proto, str(path), save_as_external_data=False)
    for f in tmp.parent.glob(tmp.name + "*"):
        f.unlink()
    return path


def pad4(img):
    """Reflect-pad an image to a multiple of 4 in each direction."""
    h, w = img.shape
    return np.pad(img, ((0, (-h) % 4), (0, (-w) % 4)), mode="reflect"), (h, w)


def run(session, raw):
    """Denoise one raw DN image (any size) with an onnxruntime session."""
    x, (h, w) = pad4(np.asarray(raw, np.float32))
    name = session.get_inputs()[0].name
    out = session.run(None, {name: x[None, None]})[0][0, 0]
    return out[:h, :w]
