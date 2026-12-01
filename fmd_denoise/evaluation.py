"""
What every method is scored with, shared by the baselines and the network so their numbers line up:
the frames and references of a field, and the results file they all write into.
"""

import csv

from . import data

RESULTS_HEADER = ["config", "field", "frame", "method", "params", "psnr", "psnr_corrected", "ssim", "seconds"]


def frames_of(root, config, field, split, n):
    """The first n frames of a field of the given split, each with its leave-one-out reference,
    the mask of pixels never saturated, and the number of frames in the reference."""
    data.require_split(field, split)
    stack = data.load_stack(root, config, field)
    mask = ~data.saturated_mask(stack)
    for k in range(min(n, len(stack))):
        yield k, data.signal(stack[k]), data.loo_reference(stack, k), mask, len(stack) - 1


def merge_csv(path, header, new_rows, replaced):
    """Rows already in path whose (config, method) was not rerun, then the new rows. So a rerun of
    one method or one configuration keeps every other result."""
    kept = []
    if path.exists():
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                if (r["config"], r["method"]) not in replaced:
                    kept.append([r[h] for h in header])
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(kept + new_rows)


def read_results(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["field"], r["frame"] = int(r["field"]), int(r["frame"])
        for k in ("psnr", "psnr_corrected", "ssim", "seconds"):
            r[k] = float(r[k])
    return rows
