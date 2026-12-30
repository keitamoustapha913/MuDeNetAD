"""Measure resolution bottlenecks and transfer a fine color-deviation classifier."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch.nn import functional as F

from localization_metrics import load_mask

from . import site_transfer_residual as tr
from . import site_transfer_residual_check as rc
from .data import read


def grid_limit(truth, shape, width):
    size, target = rc.areas(truth, shape, width)
    order = np.argsort(-target / size.clip(1), axis=1)
    area = size[order].cumsum(1)
    overlap = np.take_along_axis(target, order, axis=1).cumsum(1)
    return (2 * overlap / (area + target.sum(1, keepdims=True)).clip(1)).max(1)


def read_grid(path):
    return cv.resize(read(path), (128, 128), interpolation=cv.INTER_AREA)


def read_grids(root):
    return tuple(
        np.stack([read_grid(p) for p in sorted(root.glob(pat))])
        for pat in ("train/good/*.png", "validation/good/*.png", "test/*/*.png")
    )


def colors(x):
    b, g, r = np.moveaxis(x.astype("f"), -1, 0)
    return np.stack([(b + g + r) / 3, r - b, g - (r + b) / 2], -1)


def keys(x):
    return tuple(
        np.moveaxis(
            np.clip(np.rint(x / [4, 3, 3] + [0, 85, 85]), 0, [64, 170, 170]).astype(
                np.int32
            ),
            -1,
            0,
        )
    )


def describe_fine(train, queries):
    train = colors(train)
    center = train.mean(0)
    scale = train.std(0).clip(3)
    lower = train.min(0)
    upper = train.max(0)
    empty = np.ones((65, 171, 171), bool)
    empty[keys(train)] = False
    distance = distance_transform_edt(empty).astype("f")

    def describe(batch):
        x = colors(batch)
        deviation = np.abs(x - center) / scale
        outside = (np.maximum(x - upper, lower - x).clip(0)) / 3
        novelty = distance[keys(x)][..., None]
        return (
            torch.from_numpy(
                np.log1p(np.concatenate([deviation, outside, novelty], -1))
            )
            .permute(0, 3, 1, 2)
            .contiguous()
        )

    return torch.cat(
        [describe(queries[i : i + 32]) for i in range(0, len(queries), 32)]
    )


def assemble(train, val, test):
    clean, changed, masks = tr.training_edits(train.astype("f"))
    inputs = describe_fine(train[:-48], np.concatenate([clean, changed]))
    y = torch.from_numpy(
        np.concatenate([np.zeros(clean.shape[:3], bool), masks])
    ).float()
    test_x = describe_fine(train, np.concatenate([val, test]))
    return inputs, y, test_x


def training_crops(x, y, step):
    if step == 4:
        return F.avg_pool2d(x, 4), F.avg_pool2d(y, 4)
    if step != 1:
        raise ValueError("Expected step 1 or 4")
    rng = np.random.default_rng(42)
    positions = []
    for mask in y.numpy():
        ys, xs = np.where(mask)
        if len(ys):
            i = rng.integers(len(ys))
            center = np.array([ys[i], xs[i]])
        else:
            center = rng.integers(128, size=2)
        positions.append((center - rng.integers(32, size=2)).clip(0, 96))
    images, targets = [], []
    for i, (a, b) in enumerate(positions):
        images.append(x[i, :, a : a + 32, b : b + 32])
        targets.append(y[i, a : a + 32, b : b + 32])
    return torch.stack(images), torch.stack(targets)


def score_at(bank, roots, seed, step):
    groups = {r: training_crops(*bank[r][:2], step) for r in roots}
    output = {}
    for r in roots:
        model = tr.fit([groups[q] for q in roots if q != r], seed)
        query = bank[r][-1]
        output[r] = tr.score(model, query if step == 1 else F.avg_pool2d(query, step))
        print(seed, step, r.name, flush=True)
    return output


def peak(scores, n):
    return tr.expand(scores[n:], scores[n:] > scores[:n].max())


def row_counts(fields, n, size, target):
    masks = np.stack([peak(scores, n) for scores in fields], 1).reshape(
        len(target), len(fields), -1
    )
    return np.stack(
        [
            masks @ size,
            np.broadcast_to(target.sum(1, keepdims=True), masks.shape[:2]),
            (masks * target[:, None]).sum(2),
        ],
        2,
    )


def assess_resolution(low, high, n, truth, shape):
    down = F.avg_pool2d(torch.from_numpy(high), 4).numpy()
    up = low.repeat(4, 1).repeat(4, 2)
    a = row_counts([low, down], n, *rc.areas(truth, shape, 32))
    b = row_counts([high, (high + up) / 2], n, *rc.areas(truth, shape, 128))
    return np.concatenate([a, b], 1)


def summarize_resolution(roots, metadata, px, seed):
    rows = []
    labels = []
    for r in roots:
        n, paths, truth, shape = metadata[r]
        values = assess_resolution(px[seed, 4][r], px[seed, 1][r], n, truth, shape)
        categories = [p.parent.name for p in paths]
        print(seed, r.name, rc.metrics(values, categories), flush=True)
        rows.append(values)
        labels.extend(categories)
    return np.concatenate(rows), labels


def refine(scores, n):
    down = F.avg_pool2d(torch.from_numpy(scores), 4).numpy()
    mask = peak(down, n).repeat(4, 1).repeat(4, 2)
    logits = scores[n:]
    inside = mask & (logits > 0)
    grown = tr.expand(logits, inside)
    return np.stack([mask, inside, grown, grown | peak(scores, n)], 1)


def blend_masks(coarse, fine, n):
    base = peak(coarse, n).repeat(4, 1).repeat(4, 2)
    extra = peak(fine, n)
    present = base.any((1, 2), keepdims=True)
    return np.stack(
        [
            base,
            extra,
            base | extra,
            np.where(present, base, extra),
            np.where(extra.any((1, 2), keepdims=True), extra, base),
        ],
        1,
    )


def compare_masks(masks, truth, shape):
    size, target = rc.areas(truth, shape, 128)
    flat = masks.reshape(len(target), masks.shape[1], -1)
    return np.stack(
        [
            flat @ size,
            np.broadcast_to(target.sum(1, keepdims=True), flat.shape[:2]),
            (flat * target[:, None]).sum(2),
        ],
        2,
    )


def inventory_scores(roots):
    from . import site_patch_inventory as pi
    from . import site_patch_match as pm

    source, query = {}, {}
    for r in roots:
        train, val, test, *_ = rc.data(r)
        matches = pm.prep(train, val, test)
        counts = pi.make_counts(train, val, test)
        clean, _, masks = tr.training_edits(train)
        y = torch.from_numpy(
            np.concatenate([np.zeros(clean.shape[:3], bool), masks])
        ).float()
        source[r] = (pi.inputs(matches[0], counts[0], 3), y)
        query[r] = pi.inputs(matches[1], counts[1], 3)
    return {
        (seed, r): tr.score(
            tr.fit([source[q] for q in roots if q != r], seed), query[r]
        )
        for seed in (42, 7)
        for r in roots
    }


def run(roots, blend=False):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Supply five distinct collections")
    inventory = inventory_scores(roots) if blend else None
    bank, meta = {}, {}
    bounds = []
    for r in roots:
        train, val, test = read_grids(r)
        paths = sorted(r.glob("test/*/*.png"))
        shape = read(paths[0]).shape[:2]
        truth = [
            None if p.parent.name == "good" else load_mask(r, p.parent.name, p, shape)
            for p in paths
        ]
        meta[r] = (len(val), paths, truth, shape)
        upper = np.stack([grid_limit(truth, shape, w) for w in (16, 32, 64, 128)], 1)
        bounds.append(upper)
        for label in ("logical_anomalies", "structural_anomalies"):
            selected = np.array([p.parent.name == label for p in paths])
            print(r.name, label, "upper", upper[selected].mean(0), flush=True)
        bank[r] = assemble(train, val, test)
    print("Order: coarse, pooled fine, fine, mean logits")
    for seed in (42, 7):
        fields = {(seed, step): score_at(bank, roots, seed, step) for step in (4, 1)}
        rows, labels = summarize_resolution(roots, meta, fields, seed)
        print(seed, "all", rc.metrics(rows, labels), flush=True)
        for mode in ["refine", "blend"] if blend else ["refine"]:
            extra = []
            for r in roots:
                n, paths, truth, shape = meta[r]
                scores = fields[seed, 1][r]
                masks = (
                    refine(scores, n)
                    if mode == "refine"
                    else blend_masks(inventory[seed, r], scores, n)
                )
                values = compare_masks(masks, truth, shape)
                extra.append(values)
                print(
                    seed,
                    r.name,
                    mode,
                    rc.metrics(values, [p.parent.name for p in paths]),
                    flush=True,
                )
            print(
                seed, "all", mode, rc.metrics(np.concatenate(extra), labels), flush=True
            )
        for label in ("logical_anomalies", "structural_anomalies"):
            print(
                label,
                "upper",
                np.concatenate(bounds)[np.array(labels) == label].mean(0),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser.add_argument("--blend", action="store_true")
    args = parser.parse_args()
    run(args.roots, args.blend)
