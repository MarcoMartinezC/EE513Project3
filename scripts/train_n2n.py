"""
Train the Noise2Noise U-Net on the training fields of all five confocal configurations, one model
for all of them.

    python scripts/train_n2n.py --data path/to/dataset --seed 1
    python scripts/train_n2n.py --data path/to/dataset --seed 1 --steps 500     # quick check

Each step: --batch pairs of --patch x --patch crops, input one raw frame, target another raw frame
of the same training field (1 to 14), squared error, one Adam step; the learning rate drops 10 times
at 70 percent of the steps. Every --val-every steps the model denoises the first --val-frames frames
of each tuning field (15 and 16), scored against the leave-one-out reference exactly as the test
fields will be, and the weights with the best mean PSNR are kept. Test fields are never loaded.

Writes models/n2n_seed<seed>.pt, results/n2n_seed<seed>_log.json and figures/n2n_training_seed<seed>.svg.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fmd_denoise import data, metrics
from fmd_denoise.evaluation import frames_of
from fmd_denoise.n2n import SCALE, PairSampler, SmallUNet, denoise, n_params, pick_device

REPO = Path(__file__).resolve().parents[1]


def validate(model, val_set, device):
    """Mean PSNR over the tuning frames, and per configuration."""
    per_config = {}
    for config, y, ref, mask in val_set:
        per_config.setdefault(config, []).append(metrics.psnr(ref, denoise(model, y, device), mask))
    means = {c: float(np.mean(v)) for c, v in per_config.items()}
    return float(np.mean(list(means.values()))), means


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", help="the dataset folder (or set FMD_ROOT)")
    ap.add_argument("--configs", nargs="*", default=data.CONFIGS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--val-frames", type=int, default=2)
    ap.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    args = ap.parse_args()

    root = data.data_root(args.data)
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    for folder in ("models", "results", "figures"):
        (REPO / folder).mkdir(exist_ok=True)

    print(f"loading training fields {data.TRAIN_FIELDS[0]}-{data.TRAIN_FIELDS[-1]} of {len(args.configs)} configurations")
    sampler = PairSampler(root, args.configs)
    val_set = [(config, y, ref, mask)
               for config in args.configs for f in data.TUNE_FIELDS
               for _, y, ref, mask, _ in frames_of(root, config, f, "tune", args.val_frames)]

    model = SmallUNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(0.7 * args.steps)], gamma=0.1)
    print(f"{n_params(model):,} parameters, training on {device}, seed {args.seed}, {args.steps} steps "
          f"of {args.batch} x {args.patch}x{args.patch}")

    v0, _ = validate(model, val_set, device)
    noisy = float(np.mean([metrics.psnr(ref, y, mask) for _, y, ref, mask in val_set]))
    log = {"step": [0], "train_mse_dn2": [None], "val_psnr": [v0], "noisy_val_psnr": noisy,
           "args": vars(args), "device": device}
    best, best_step, run, t0 = -np.inf, 0, [], time.time()
    path = REPO / "models" / f"n2n_seed{args.seed}.pt"
    for step in range(1, args.steps + 1):
        model.train()
        x_in, x_tg = sampler.sample(args.batch, args.patch, rng)
        loss = F.mse_loss(model(torch.from_numpy(x_in).to(device)), torch.from_numpy(x_tg).to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        run.append(loss.item())
        if step % args.val_every == 0 or step == args.steps:
            v, per = validate(model, val_set, device)
            log["step"].append(step)
            log["train_mse_dn2"].append(float(np.mean(run)) * SCALE ** 2)   # noisy target: includes its noise
            log["val_psnr"].append(v)
            run = []
            mark = ""
            if v > best:
                best, best_step, mark = v, step, "  best so far, saved"
                torch.save({"state": model.state_dict(), "step": step, "val_psnr": v,
                            "val_per_config": per, "args": vars(args)}, path)
            print(f"  step {step:6d}  {time.time() - t0:6.0f} s  validation {v:6.2f} dB "
                  f"(noisy {noisy:.2f}){mark}")

    log.update(best_step=best_step, best_val_psnr=best, seconds=time.time() - t0)
    (REPO / "results" / f"n2n_seed{args.seed}_log.json").write_text(json.dumps(log, indent=2))

    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(log["step"], log["val_psnr"], "o-", ms=3, color="#008ac1", label="N2N on the tuning fields")
    ax.axhline(noisy, color="#999", lw=1, label="noisy input")
    ax.plot(best_step, best, "o", ms=8, mfc="none", color="#c2703d", label=f"kept: step {best_step}")
    ax.set_xlabel("training step")
    ax.set_ylabel("PSNR vs leave-one-out ref (dB)")
    ax.set_ylim(noisy - 1, None)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(REPO / "figures" / f"n2n_training_seed{args.seed}.svg")
    print(f"done in {log['seconds'] / 60:.1f} min; best validation {best:.2f} dB at step {best_step}; "
          f"wrote {path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
