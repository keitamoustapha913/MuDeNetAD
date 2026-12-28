"""Evaluate the attachment check on recombinations of held-out normal ends."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .bridge import ends
from .data import load_normals, read
from .five_product_audit import metrics
from .site_cross_patch import Cross, nearest_table, predict, sample


def swaps(table, observed, predicted):
    # Row i supplies the left patch and column j supplies the right patch.
    actual = abs(table[:, None, :] - observed).argmin(0)
    forecast = abs(table[:, None, :] - predicted).argmin(0)
    compatible = actual[:, None, 0] == actual[None, :, 1]
    alarm = (actual[:, None, 0] != forecast[None, :, 0]) & (
        actual[None, :, 1] != forecast[:, None, 1]
    )
    return np.array(
        [
            len(observed),
            np.trace(alarm),
            compatible.sum(),
            (compatible & alarm).sum(),
            (~compatible).sum(),
            (~compatible & alarm).sum(),
        ]
    )


def report(model, val):
    base = model.bridge
    groups = [[] for _ in base.pairs]
    for image in val:
        im = base.orient(image)
        boxes = ends(im, base.cut)
        if len(boxes) != 2:
            continue
        row = sample(im, boxes, base)
        if row is not None:
            groups[nearest_table(base, boxes)].append(row)
    for name, net in (("real", model.net), ("shuffled", model.shuffled)):
        counts = np.zeros(6, dtype=int)
        for table, rows in zip(base.pairs, groups, strict=True):
            if rows:
                patches, observed = map(np.stack, zip(*rows, strict=True))
                counts += swaps(table, observed, predict(net, patches))
        print(name, counts.tolist(), flush=True)


def isolated(model, root, rotate=False):
    """Report localized defects separately from full-frame annotations."""
    groups = [[] for _ in range(7)]
    for path in sorted(root.glob("test/*/*.png")):
        group = path.parent.name
        if group == "structural_anomalies":
            continue
        image = read(path)
        blank = np.zeros(image.shape[:2], bool)
        if rotate:
            rotated = np.ascontiguousarray(np.rot90(image))
            masks = [np.rot90(m, -1) for m in model.options(rotated, np.rot90(blank))]
        else:
            masks = model.options(image, blank)
        truth = load_mask(root, group, path, blank.shape) if group != "good" else blank
        if truth.all():
            continue
        for rows, m in zip(groups, masks, strict=True):
            rows.append(
                (group, (int(truth.sum()), int((truth & m).sum()), int(m.sum())))
            )
    for label, rows in zip(
        (
            "other",
            "pairs",
            "continuous",
            "shuffled",
            "patch",
            "pairs_global",
            "patch_global",
        ),
        groups,
        strict=True,
    ):
        print(label, len(rows), metrics(rows, 80), flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    rotate = "--rotate" in sys.argv[2:]
    if rotate:
        train, val = [
            np.ascontiguousarray(np.rot90(x, axes=(1, 2))) for x in (train, val)
        ]
    for seed in (42, 7):
        model = Cross.learn(train, val, seed)
        if model is not None:
            report(model, val)
            isolated(model, root, rotate)
        else:
            print(seed, "No validated pair model", flush=True)
