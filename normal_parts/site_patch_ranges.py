"""Learn patch novelty across products from normal ranges at three spatial scales."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from localization_metrics import load_mask

from . import site_grid_resolution as gr
from . import site_transfer_residual as tr
from .site_set_completion_check import report


def patch_features(batch):
    x = torch.from_numpy(batch).float().permute(0, 3, 1, 2)
    b, g, r = x.unbind(1)
    c = torch.stack([(b + g + r) / 3, (r - b) * 4, (g - (b + r) / 2) * 5], 1)

    def smooth(z, k):
        return F.avg_pool2d(z, k, 1, k // 2, count_include_pad=False)

    m = smooth(c, 3)
    std = (smooth(c * c, 3) - m * m).clamp(min=0).sqrt()
    fine = (c - m).abs()
    return torch.cat([c, std * 2, fine * 2, (m - smooth(c, 9)) * 2], 1)


def bank(seed, n=36):
    rng = torch.Generator().manual_seed(seed)
    w = F.normalize(torch.randn(n, 12, generator=rng), dim=1)
    return torch.cat([torch.eye(12), w])


def bounds(train, w):
    lo, hi = [], []
    for b in np.array_split(train, (len(train) + 15) // 16):
        vals = F.conv2d(patch_features(b), w[:, :, None, None])
        lo.append(vals.amin(0))
        hi.append(vals.amax(0))
    return torch.stack(lo).amin(0), torch.stack(hi).amax(0)


def ranges(reference):
    low, high = reference
    kernel = np.ones((9, 9), "B")
    local_low = torch.from_numpy(np.stack([cv.erode(x, kernel) for x in low.numpy()]))
    local_high = torch.from_numpy(
        np.stack([cv.dilate(x, kernel) for x in high.numpy()])
    )
    return [
        (low, high),
        (local_low, local_high),
        (low.amin((1, 2), keepdim=True), high.amax((1, 2), keepdim=True)),
    ]


def outside(batch, w, reference):
    vals = F.conv2d(patch_features(batch), w[:, :, None, None]).contiguous()
    out = []
    for l, h in reference:
        extra = torch.maximum(l - vals, vals - h).clamp(min=0)
        out.extend(
            [
                extra[:, :3].amax(1),
                extra[:, 3:12].amax(1),
                extra[:, 12:].amax(1),
                extra[:, 12:].mean(1),
            ]
        )
    return torch.stack(out, 1)


def extract(batch, w, reference):
    limits = ranges(reference)
    return torch.cat(
        [
            outside(b, w, limits).half()
            for b in np.array_split(batch, (len(batch) + 15) // 16)
        ]
    )


def balanced_edits(train):
    """Give each clean photo every edit type while retaining the mask schedule."""
    if len(train) < 49:
        raise ValueError("Need 48 edit sources and at least one reference image")
    clean = train[-48:].astype("f")
    ordered = np.concatenate([np.roll(clean, i, axis=0) for i in range(3)])
    changed, masks = tr.edits(ordered, 113)
    return clean, changed, masks


def training(train, w, *, balanced=False):
    if balanced:
        clean, changed, masks = balanced_edits(train)
    else:
        clean, changed, masks = tr.training_edits(train.astype("f"))
    inputs = extract(np.concatenate([clean, changed]), w, bounds(train[:-48], w))
    y = torch.from_numpy(
        np.concatenate([np.zeros(clean.shape[:3], bool), masks])
    ).float()
    return gr.training_crops(inputs.float().log1p(), y, 1)


def visible_labels(x, y):
    """Exclude synthetic positives with zero evidence in both 3x3 layers' field."""
    signal = x.amax(1, keepdim=True)
    visible = F.max_pool2d(signal, 5, 1, 2)[:, 0] > 0
    return x, y * visible


def neural(sources, x, seed, channels):
    model = tr.fit([(a[:, channels], b) for a, b in sources], seed)
    return np.concatenate(
        [tr.score(model, b[:, channels].float().log1p()) for b in x.split(16)]
    )


def regions(scores, n):
    pooled = np.stack([cv.blur(im, (5, 5)) for im in scores])
    seeds = pooled[n:] > pooled[:n].max()
    return tr.expand(scores[n:], seeds)


def direct(x, n):
    values = x[:, 10].float().numpy()
    mean = np.stack([cv.blur(im, (5, 5)) for im in values])
    limit = mean[:n].max()
    return tr.expand(mean[n:] - limit * 0.25, mean[n:] > limit)


def alarm_seeds(x, scores, n):
    """Start warnings from either source, excluding very weak projection changes."""
    pooled = np.stack([cv.blur(im, (5, 5)) for im in scores])
    mean = np.stack([cv.blur(im, (5, 5)) for im in x[:, 10].float().numpy()])
    seeds = (pooled[n:] > pooled[:n].max()) | (mean[n:] > max(3, mean[:n].max()))
    return seeds


def bounded_union(x, scores, n):
    return tr.expand(scores[n:], alarm_seeds(x, scores, n))


def compare(sources, x, n, seed):
    local = neural(sources, x, seed, slice(0, 4))
    full = neural(sources, x, seed, slice(None))
    raw = direct(x, n)
    learned = regions(full, n)
    return np.stack(
        [raw, regions(local, n), learned, learned | raw, bounded_union(x, full, n)], 1
    )


def fill_empty(base, extra):
    """Use one prediction per photo. The pixel counts suffice for this comparison."""
    if base.shape != (len(extra), 3) or np.any(base[:, 1:2] != extra[:, :, 1]):
        raise ValueError("Incompatible reference pixel counts")
    filled = np.where(base[:, None, :1] > 0, base[:, None], extra)
    return np.concatenate([base[:, None], filled], axis=1)


def run(
    roots,
    inventory=False,
    *,
    specialists=False,
    balanced=False,
    visible=False,
    typical=False,
):
    if typical:
        if specialists or visible:
            raise ValueError("Typical distances require unfiltered mixed training")
        from . import site_patch_typical

        balanced = True
    comparison = compare
    if specialists:
        from .site_patch_specialists import compare as comparison

    if typical:
        comparison = site_patch_typical.compare

    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Supply five distinct collections")
    w = bank(42)
    groups = {}
    for root in roots:
        train = np.stack(
            [gr.read_grid(p) for p in sorted(root.glob("train/good/*.png"))]
        )
        groups[root] = training(train, w, balanced=balanced)
        if typical:
            groups[root] = site_patch_typical.augment(train, groups[root])
        if visible:
            x, y = groups[root]
            groups[root] = visible_labels(x, y)
            kept = groups[root][1]
            for i, kind in enumerate(("color", "move", "replace")):
                original = y[48 + i :: 3].sum()
                remaining = kept[48 + i :: 3].sum()
                print(
                    root.name,
                    kind,
                    "removed",
                    int(original - remaining),
                    "of",
                    int(original),
                )
        print("source", root.name, flush=True)
    labels = []
    totals = {42: [], 7: []}
    for root in roots:
        prior = {}
        if inventory:
            from .site_erased_inventory import evaluate

            prior = evaluate(root, damage=True) or {}
        train, val, test = gr.read_grids(root)
        x = extract(np.concatenate([val, test]), w, bounds(train, w))
        if typical:
            extra = site_patch_typical.distances(train, np.concatenate([val, test]))
            x = torch.cat([x, extra], 1)
            del extra
        paths = sorted(root.glob("test/*/*.png"))
        categories = [p.parent.name for p in paths]
        labels.extend(categories)
        shape = gr.read(paths[0]).shape[:2]
        truth = [
            None
            if p.parent.name == "good"
            else load_mask(root, p.parent.name, p, shape)
            for p in paths
        ]
        sources = [groups[q] for q in roots if q != root]
        for seed, saved in totals.items():
            masks = comparison(sources, x, len(val), seed)
            rows = gr.compare_masks(masks, truth, shape)
            if seed in prior:
                filled = fill_empty(prior[seed], rows)
                report(f"{root.name} {seed} inventory then ranges", filled, categories)
            saved.append(rows)
            report(f"{root.name} {seed}", rows, categories)
    for seed, rows in totals.items():
        report(f"all {seed}", np.concatenate(rows), labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    parser.add_argument(
        "--inventory",
        action="store_true",
        help="Also measure filling blank predictions on collections with a learned inventory",
    )
    parser.add_argument(
        "--specialists",
        action="store_true",
        help="Compare separate color and movement classifiers",
    )
    parser.add_argument(
        "--balanced",
        action="store_true",
        help="Apply each synthetic edit type once per source photo",
    )
    parser.add_argument(
        "--visible",
        action="store_true",
        help="Treat edits with an entirely zero 5x5 observation as background",
    )
    parser.add_argument(
        "--typical",
        action="store_true",
        help="Compare balanced training with and without distances to typical appearance",
    )
    args = parser.parse_args()
    run(
        args.roots,
        args.inventory,
        specialists=args.specialists,
        balanced=args.balanced,
        visible=args.visible,
        typical=args.typical,
    )
