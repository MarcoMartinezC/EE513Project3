"""
Export the trained network to ONNX, check the export, make an 8-bit version, and time everything.

    python scripts/export_onnx.py --data path/to/dataset

1. Export models/n2n_seed<seed>.pt to deploy/n2n.onnx (raw DN in, denoised DN out, any size in
   steps of 4; one file with the weights inside).
2. Check: the largest difference between onnxruntime and PyTorch on frame 0 of every test field.
3. 8-bit: static quantization of weights and activations (onnxruntime, QDQ format, per channel),
   calibrated on raw frames of the training fields only, to deploy/n2n_int8.onnx. Its cost: PSNR on
   frame 0 of every test field against the leave-one-out reference, paired with the 32-bit model.
4. Speed on one test frame (512 x 512): each runtime runs once to warm up (discarded) and then
   --runs more times; mean ± sd. BM3D (CPU) is timed the same way for comparison.

Writes deploy/n2n.onnx, deploy/n2n_int8.onnx and results/deploy.json.
"""

import argparse
import json
import logging
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fmd_denoise import data, deploy, metrics
from fmd_denoise.baselines import METHODS
from fmd_denoise.evaluation import frames_of
from fmd_denoise.n2n import SmallUNet, denoise, pick_device
from fmd_denoise.noise import load_models

REPO = Path(__file__).resolve().parents[1]


def hardware():
    cpu = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        try:
            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                 text=True).stdout.strip() or cpu
        except OSError:
            pass
    return f"{cpu}, {platform.system()} {platform.release()}"


def timed(fn, runs):
    fn()                                           # warm-up, discarded
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        t.append(time.perf_counter() - t0)
    t = 1000 * np.array(t)
    return {"mean_ms": float(t.mean()), "sd_ms": float(t.std(ddof=1)), "runs": runs}


class Calibration(CalibrationDataReader):
    """Raw training-field frames for the 8-bit calibration: never a test field."""

    def __init__(self, root, configs, n_per_config=4, side=128, seed=0):
        rng = np.random.default_rng(seed)
        feeds = []
        for config in configs:
            for _ in range(n_per_config):
                f = int(rng.choice([f for f in data.TRAIN_FIELDS if (config, f) not in data.EXCLUDE]))
                data.require_split(f, "train")
                stack = data.load_stack(root, config, f)
                k = rng.integers(len(stack))
                sh, sw = min(side, stack.shape[1]) // 4 * 4, min(side, stack.shape[2]) // 4 * 4
                r, c = rng.integers(stack.shape[1] - sh + 1), rng.integers(stack.shape[2] - sw + 1)
                feeds.append({"raw": stack[k, r:r + sh, c:c + sw].astype(np.float32)[None, None]})
        self.it = iter(feeds)

    def get_next(self):
        return next(self.it, None)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", help="the dataset folder (or set FMD_ROOT)")
    ap.add_argument("--configs", nargs="*", default=data.CONFIGS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--bm3d-runs", type=int, default=5)
    ap.add_argument("--device", default="auto", help="GPU timing for PyTorch, if available")
    args = ap.parse_args()
    root = data.data_root(args.data)
    out_dir = REPO / "deploy"
    report = {"hardware": hardware()}

    net = SmallUNet()
    net.load_state_dict(torch.load(REPO / "models" / f"n2n_seed{args.seed}.pt", map_location="cpu",
                                   weights_only=False)["state"])
    net.eval()
    path32 = deploy.export(net, out_dir / "n2n.onnx")
    print(f"exported {path32.relative_to(REPO)} ({path32.stat().st_size / 1e3:.0f} kB)")
    s32 = ort.InferenceSession(str(path32), providers=["CPUExecutionProvider"])

    # 3. 8-bit version, calibrated on training fields only
    logging.getLogger().setLevel(logging.ERROR)
    path8 = out_dir / "n2n_int8.onnx"
    quantize_static(str(path32), str(path8), Calibration(root, args.configs), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    s8 = ort.InferenceSession(str(path8), providers=["CPUExecutionProvider"])
    print(f"quantized {path8.relative_to(REPO)} ({path8.stat().st_size / 1e3:.0f} kB)")

    # 2 and 3: check the export and score both versions on frame 0 of every test field
    max_diff, rows, example = 0.0, [], None
    for config in args.configs:
        for f in data.TEST_FIELDS:
            k, y, ref, mask, _ = next(frames_of(root, config, f, "test", 1))
            raw = y + data.BLACK
            o32, o8 = deploy.run(s32, raw), deploy.run(s8, raw)
            torch_out = denoise(net, y, "cpu") + data.BLACK
            max_diff = max(max_diff, float(np.abs(o32 - torch_out).max()))
            rows.append({"config": config, "field": f,
                         "psnr32": metrics.psnr(ref, o32 - data.BLACK, mask),
                         "psnr8": metrics.psnr(ref, o8 - data.BLACK, mask)})
            if example is None:
                example = (config, raw, y)
    d = [r["psnr8"] - r["psnr32"] for r in rows]
    lo, hi = metrics.bootstrap_ci(d)
    report["export_check_max_abs_diff_dn"] = max_diff
    report["int8_cost_db"] = {"mean": float(np.mean(d)), "sd": float(np.std(d, ddof=1)), "ci95": [lo, hi],
                              "fields": len(d), "psnr32_mean": float(np.mean([r["psnr32"] for r in rows])),
                              "psnr8_mean": float(np.mean([r["psnr8"] for r in rows]))}
    report["sizes_kB"] = {"fp32": path32.stat().st_size / 1e3, "int8": path8.stat().st_size / 1e3}
    print(f"export check: largest |onnxruntime − PyTorch| over {len(rows)} test frames = {max_diff:.1e} DN")
    print(f"8-bit cost on {len(d)} test fields: {np.mean(d):+.3f} ± {np.std(d, ddof=1):.3f} dB "
          f"[{lo:+.3f}, {hi:+.3f}] (32-bit {report['int8_cost_db']['psnr32_mean']:.2f} dB, "
          f"8-bit {report['int8_cost_db']['psnr8_mean']:.2f} dB)")

    # 4. speed on one test frame (512 x 512 for FMD)
    config, raw, y = example
    size = f"{raw.shape[0]} x {raw.shape[1]}"
    report["image"] = f"{size}, frame 0 of {config} field {data.TEST_FIELDS[0]}"
    model = load_models(REPO / "results" / "noise_models.json")[config]
    params = json.loads((REPO / "results" / "tuned_params.json").read_text())[config]["BM3D"]
    times = {"N2N, onnxruntime CPU, 32-bit": timed(lambda: deploy.run(s32, raw), args.runs),
             "N2N, onnxruntime CPU, 8-bit": timed(lambda: deploy.run(s8, raw), args.runs)}
    with torch.no_grad():
        t_cpu = torch.from_numpy((y / 255.0).astype(np.float32))[None, None]
        times["N2N, PyTorch CPU"] = timed(lambda: net(t_cpu), args.runs)
        device = pick_device(args.device)
        if device != "cpu":
            gpu_net = SmallUNet().to(device)
            gpu_net.load_state_dict(net.state_dict())
            gpu_net.eval()
            t_gpu = t_cpu.to(device)
            sync = torch.cuda.synchronize if device == "cuda" else torch.mps.synchronize
            times[f"N2N, PyTorch GPU ({device})"] = timed(lambda: (gpu_net(t_gpu), sync()), args.runs)
    times["BM3D (with Anscombe), CPU"] = timed(lambda: METHODS["BM3D"][0](y, model, **params), args.bm3d_runs)
    report["timing"] = times
    print(f"\nms per {size} frame on {report['hardware']}: mean ± sd after one discarded warm-up run")
    print("| method | ms | runs |")
    print("|---|---|---|")
    for name, t in times.items():
        print(f"| {name} | {t['mean_ms']:.1f} ± {t['sd_ms']:.1f} | {t['runs']} |")
    (REPO / "results" / "deploy.json").write_text(json.dumps(report, indent=2))
    print("\nwrote deploy/n2n.onnx, deploy/n2n_int8.onnx, results/deploy.json")


if __name__ == "__main__":
    main()
