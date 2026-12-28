"""Evaluate the same network on held-out disks across all five collections."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals, read
from .site_color_crops import crops, edit
from .site_color_field import calibrate, field, fit, maps


def patches(root, split, seed):
    return np.stack(list(crops(load_normals(root / split / "good"), seed)))


def check(net, val, test):
    limit = np.quantile(maps(net, val).max((1, 2)), 0.95)
    alarms = (maps(net, test).max((1, 2)) > limit).sum()
    for amount, offset in ((0.5, 0), (1.0, 0), (1.0, 1), (1.0, 4)):
        edited, masks = zip(*(edit(p, amount) for p in test), strict=True)
        changed = np.stack(edited)
        channel = changed[..., 0]
        area = np.stack(masks)
        channel[area] = np.minimum(255, channel[area].astype(int) + offset)
        pred = maps(net, changed) > limit
        truth = np.stack(masks)[:, 10:-10, 10:-10]
        ok = truth.any((1, 2))
        a = (pred & truth).sum((1, 2))[ok]
        dice = 2 * a / (pred.sum((1, 2)) + truth.sum((1, 2)))[ok]
        yield amount, offset, alarms, len(dice), (a > 0).sum(), dice.mean() * 100


def whole(net, root):
    """Report every nonempty full-image alarm for comparison with prior masks."""
    from localization_metrics import load_mask

    limit = calibrate(
        net, (read(p) for p in sorted((root / "validation/good").glob("*.png")))
    )
    for path in sorted(root.glob("test/*/*.png")):
        image = read(path)
        pred = field(net, image) > limit
        if not pred.any():
            continue
        group = path.parent.name
        truth = (
            load_mask(root, group, path, pred.shape)
            if group != "good"
            else np.zeros_like(pred)
        )
        yield (
            group + "/" + path.stem,
            int(truth.sum()),
            int((truth & pred).sum()),
            int(pred.sum()),
        )


def run(roots, sources, full=False, jitter=False, normalize=False):
    bank = np.concatenate([patches(r, "train", 13) for r in sources])
    nets = {s: fit(bank, s, jitter=jitter, normalize=normalize) for s in (42, 7)}
    for root in roots:
        val, test = patches(root, "validation", 23), patches(root, "test", 37)
        delta = []
        for patch in test:
            changed, mask = edit(patch, 1)
            if mask.any():
                delta.append(np.abs(changed.astype("f") - patch)[mask].mean())
        print(root.name, "median absolute channel change", np.median(delta), flush=True)
        for s, net in nets.items():
            for row in check(net, val, test):
                print(root.name, s, *row, flush=True)
            if full:
                for row in whole(net, root):
                    print(root.name, s, "whole", *row, flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs=5)
    parser.add_argument("--sources", type=Path, nargs=3, required=True)
    parser.add_argument("--whole", action="store_true")
    parser.add_argument("--jitter", action="store_true")
    parser.add_argument("--normalize", action="store_true")
    args = parser.parse_args()
    run(args.roots, args.sources, args.whole, args.jitter, args.normalize)
