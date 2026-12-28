"""Compare counting and one-to-one assignment with identical grid predictions."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .five_product_audit import COUNTS, audit
from .grid_context import describe
from .site_agreement import Agreement
from .site_chromatic_review import ColorReview
from .site_correspond_gate import Inventory
from .site_remnant import Review
from .site_segment import calibrate, evidence, fit, masks, samples, scores


def run(roots, *, mobile_only=True, review=False, color=False):
    if len(roots) != 5 or {r.name for r in roots} != COUNTS.keys():
        raise ValueError("Supply the five collections")
    review = review or color
    groups = {}
    seeds = (42, 7)
    for root in roots:
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        inventories = []
        for seed in seeds:
            inventory, stats = Inventory.learn(
                train, val, seed, mobile_only=mobile_only
            )
            print(root.name, seed, stats, inventory is not None, flush=True)
            reviewer = (
                Review.learn(train, val, inventory, seed)
                if review and inventory
                else None
            )
            tint = ColorReview.learn(train, val, seed) if color else None
            inventories.append((inventory, reviewer, tint))
        model = Agreement(np.stack([describe(im) for im in train]))
        groups[root] = (
            model,
            samples(model, np.stack([describe(im) for im in val])),
            inventories,
        )
        del train, val
    names = ("base", "count", "matched", "gap", "guarded")
    if review:
        names += ("intact", "hidden", "joint", "local", "deficit")
    if color:
        names += ("grid_color", "deficit_color")
    records = {(seed, n): {} for seed in seeds for n in names}
    for root, (model, (clean, _, _), inventories) in groups.items():
        training = [v for r, (_, v, _) in groups.items() if r != root]
        nets = [(fit(training, seed), False) for seed in seeds]
        limits = calibrate(scores(clean, nets))
        for record in records.values():
            record[root.name] = {}
        for path in sorted(root.glob("test/*/*.png")):
            im = read(path)
            s = scores(evidence(model, describe(im))[None], nets)[0]
            base = list(masks(s, limits, im.shape[:2]))[2:]
            group = path.parent.name
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            for seed, (inv, reviewer, tint), mask in zip(
                seeds, inventories, base, strict=True
            ):
                options = inv.options(im, mask) if inv else [mask] * 4
                if review:
                    options += (
                        reviewer.options(im, inv, mask, options[1])
                        if reviewer
                        else [mask] * 5
                    )
                if color:
                    stain = tint.mask(im)
                    options += [mask | stain, options[-1] | stain]
                for n, m in zip(names, [mask, *options], strict=True):
                    records[seed, n][root.name][group + "/" + path.stem] = [
                        int(truth.sum()),
                        int((truth & m).sum()),
                        int(m.sum()),
                    ]
        print(root.name, "scored", flush=True)
    for (seed, label), data in records.items():
        for name, g, row in audit(data):
            if name == "all" or data[name] != records[seed, "base"][name]:
                print(seed, label, name, g, row, flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    parser.add_argument("--allow-stationary", action="store_true")
    parser.add_argument("--review", action="store_true")
    parser.add_argument("--color", action="store_true")
    args = parser.parse_args()
    run(
        args.roots,
        mobile_only=not args.allow_stationary,
        review=args.review,
        color=args.color,
    )
