"""
Denoise a folder of raw confocal frames with the exported Noise2Noise model. Needs only numpy,
OpenCV and onnxruntime: no PyTorch.

    python denoise_fmd.py samples/raw out/
    python denoise_fmd.py samples/raw out/ --reference samples/reference     # also score it
    python denoise_fmd.py samples/raw out/ --model deploy/n2n_int8.onnx      # the 8-bit model

Every .png or .tif in the input folder is read as a raw 8-bit frame (black level 3 DN, as in FMD).
For each, the output folder gets <name>.png (denoised, 8-bit), <name>_16bit.png (denoised, DN x 256,
keeping the sub-DN precision) and <name>_before_after.png (input and output side by side, same
contrast). With --reference, a <name>.npy there (the mean of the other frames of that field, in raw
DN) is used to print the PSNR of the input and of the output, peak 255 DN.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
EXTS = {".png", ".tif", ".tiff"}


def pad4(img):
    h, w = img.shape
    return np.pad(img, ((0, (-h) % 4), (0, (-w) % 4)), mode="reflect"), (h, w)


def denoise(session, raw):
    x, (h, w) = pad4(raw.astype(np.float32))
    return session.run(None, {session.get_inputs()[0].name: x[None, None]})[0][0, 0][:h, :w]


def psnr(ref, est):
    return float(10 * np.log10(255.0 ** 2 / np.mean((np.clip(est, 0, 255) - ref) ** 2)))


def side_by_side(before, after):
    top = max(np.percentile(after, 99.5), 1.0)
    to8 = lambda a: np.clip(255 * (a - 3.0) / (top - 3.0), 0, 255).astype(np.uint8)
    gap = np.full((before.shape[0], 8), 255, np.uint8)
    return np.hstack([to8(before), gap, to8(after)])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("input", type=Path, help="folder of raw 8-bit frames")
    ap.add_argument("output", type=Path, help="folder for the results (created if missing)")
    ap.add_argument("--model", type=Path, default=HERE / "deploy" / "n2n.onnx")
    ap.add_argument("--reference", type=Path, help="folder of <name>.npy references, to print PSNR")
    args = ap.parse_args()
    if not args.model.exists():
        sys.exit(f"no model at {args.model}: run scripts/export_onnx.py, or pass --model")
    files = sorted(p for p in args.input.iterdir() if p.suffix.lower() in EXTS)
    if not files:
        sys.exit(f"no .png or .tif files in {args.input}")
    args.output.mkdir(parents=True, exist_ok=True)
    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    print(f"{args.model.name} on {len(files)} frame(s), onnxruntime {ort.__version__}, CPU")
    for p in files:
        raw = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if raw is None:
            print(f"  {p.name}: could not read, skipped")
            continue
        raw = raw[..., 0] if raw.ndim == 3 else raw
        t0 = time.perf_counter()
        out = denoise(session, raw)
        ms = 1000 * (time.perf_counter() - t0)
        cv2.imwrite(str(args.output / f"{p.stem}.png"), np.clip(np.round(out), 0, 255).astype(np.uint8))
        cv2.imwrite(str(args.output / f"{p.stem}_16bit.png"), np.clip(np.round(out * 256), 0, 65535).astype(np.uint16))
        cv2.imwrite(str(args.output / f"{p.stem}_before_after.png"), side_by_side(raw.astype(np.float32), out))
        line = f"  {p.name}: {raw.shape[1]} x {raw.shape[0]}, {ms:.0f} ms"
        ref_path = args.reference / f"{p.stem}.npy" if args.reference else None
        if ref_path and ref_path.exists():
            ref = np.load(ref_path).astype(np.float32)
            line += f";  PSNR against the reference: input {psnr(ref, raw.astype(np.float32)):.2f} dB, " \
                    f"denoised {psnr(ref, out):.2f} dB"
        print(line)
    print(f"wrote {args.output}/")


if __name__ == "__main__":
    main()
