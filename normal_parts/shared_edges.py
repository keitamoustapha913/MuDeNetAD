"""Fit one surface classifier on normal regions pooled across products."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import change_regions, surface_choice, surface_indent
from . import surface_coherence as edge
from .data import load_normals, read

WINDOWS = (3, 9)


def sample(images, mask, seed=42, amount=768):
    # Both classes come from the same crop, with identical border handling.
    rng = np.random.default_rng(seed)
    y, x = np.where(mask)
    normal, edited = [], []
    for i, j in rng.integers([len(images), len(y)], size=(amount, 2)):
        v, u = np.clip((y[j] - 48, x[j] - 48), 0, np.array(mask.shape) - 96)
        patch = images[i, v : v + 96, u : u + 96]
        edit = surface_indent.damage if rng.random() < 0.5 else surface_choice.split
        changed, target = edit(patch, patch, rng)
        inside = mask[v : v + 96 : 3, u : u + 96 : 3]
        cy, cx = np.where((target[::3, ::3] > 0.5) & inside)
        if not len(cy):
            continue
        idx = rng.integers(len(cy), size=32)
        normal.append(edge.describe(patch, True)[cy[idx], cx[idx]])
        edited.append(edge.describe(changed, True)[cy[idx], cx[idx]])
    if not normal:
        raise ValueError("No edit intersected the surface")
    return torch.from_numpy(np.concatenate(normal)), torch.from_numpy(
        np.concatenate(edited)
    )


def training_sets(roots):
    regions = {}
    data = {}
    for root in roots:
        train = load_normals(root / "train/good")
        fit_images = train[np.arange(len(train)) % 5 != 0]
        del train
        masks = (
            change_regions.stable(fit_images)
            if min(fit_images.shape[1:3]) >= 96
            else []
        )
        regions[root] = masks
        data[root] = [sample(fit_images, mask) for mask in masks]
        del fit_images
    return regions, data


def pooled(data, seeds=(42, 7)):
    merged = tuple(torch.cat(items) for items in zip(*data, strict=True))
    return {str(s): edge.fit(merged, s, steps=2200) for s in seeds}


def exclude(by_root, root):
    others = [
        pair for group, pairs in by_root.items() if group != root for pair in pairs
    ]
    if not others:
        raise ValueError("Need another product with training patches")
    return pooled(others)


def fit(roots):
    regions, by_root = training_sets(roots)
    data = [pair for pairs in by_root.values() for pair in pairs]
    if not data:
        return regions, {}
    return regions, pooled(data)


def fields(im, masks, models):
    out = {s: [] for s in models}
    for mask in masks:
        crop = edge.region(mask)
        desc = edge.describe(im[crop], True)
        for seed, model in models.items():
            raw = edge.field(model, desc, mask[crop][::3, ::3], 1)
            out[seed].append([cv.blur(raw, (k, k)) for k in WINDOWS])
    return out


def peaks(maps):
    return np.array([[float(f.max()) for f in row] for row in maps])


def calibrate(root, masks, models):
    refs = []
    for files in [
        sorted((root / "train/good").glob("*.png"))[::5],
        sorted((root / "validation/good").glob("*.png")),
    ]:
        observations = [
            {s: peaks(f) for s, f in fields(read(p), masks, models).items()}
            for p in files
        ]
        refs.append(
            {s: np.maximum.reduce([r[s] for r in observations]) for s in models}
        )
    return {s: np.stack([r[s] for r in refs]) for s in models}


def candidates(maps, masks, limits):
    response = peaks(maps)
    for i, j in np.argwhere(response > limits.min(0)):
        yield (
            int(i),
            int(j),
            float(response[i, j]),
            [edge.outline(maps[i][j], masks[i], t) for t in (0.6, 0.3)],
        )


POLICIES = ("validation", "both", "scales", "stable")


def decision(limits, options, policy):
    """Select the wider outline at the strongest normalized peak."""
    if policy not in POLICIES:
        raise ValueError("Invalid edge policy")
    high = limits.max(0)
    threshold = limits[1] if policy == "validation" else high
    if policy == "stable":
        threshold = high + np.ptp(limits, axis=0)
    scores = {}
    for i, j, peak, pair in options:
        if peak > threshold[i, j]:
            scores[i, j] = (peak / max(threshold[i, j], 1e-6), pair[1])
    if policy in ("scales", "stable"):
        scores = {
            k: v
            for k, v in scores.items()
            if all((k[0], j) in scores for j in range(len(WINDOWS)))
        }
    if not scores:
        return None
    return max(scores.values(), key=lambda item: item[0])[1]


def select(limits, options, seed, policy):
    key = str(seed)
    if policy != "agreement":
        return decision(limits[key], options[key], policy)
    if set(limits) != {"42", "7"}:
        raise ValueError("Both runs required")
    choices = {s: decision(limits[s], options[s], "scales") for s in limits}
    return choices[key] if all(v is not None for v in choices.values()) else None


def inspector(root, masks, models, seed, policy):
    """Calibrate shared weights for a normal reference collection."""
    if not masks:
        return lambda im, previous: previous
    key = str(seed)
    selected = models if policy == "agreement" else {key: models[key]}
    limits = calibrate(root, masks, selected)

    def predict(im, previous):
        if previous.any():
            return previous
        maps = fields(im, masks, selected)
        options = {s: candidates(f, masks, limits[s]) for s, f in maps.items()}
        result = select(limits, options, seed, policy)
        return previous if result is None else result

    return predict


def collect(root, masks, models):
    if not masks:
        return None
    limits = calibrate(root, masks, models)
    results = {s: {"limits": a.tolist(), "images": {}} for s, a in limits.items()}
    for group in edge.GROUPS:
        for p in sorted((root / "test" / group).glob("*.png")):
            im = read(p)
            proposals = {
                s: list(candidates(f, masks, limits[s]))
                for s, f in fields(im, masks, models).items()
            }
            if not any(proposals.values()):
                continue
            truth = (
                np.zeros(im.shape[:2], bool)
                if group == "good"
                else load_mask(root, group, p, im.shape[:2])
            )
            for s, opts in proposals.items():
                if opts:
                    results[s]["images"][group + "/" + p.stem] = [
                        int(truth.sum()),
                        [
                            [i, j, v, [edge.count(m, truth)[1:] for m in choices]]
                            for i, j, v, choices in opts
                        ],
                    ]
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument(
        "--exclude",
        action="store_true",
        help="Exclude each evaluated product from classifier training",
    )
    args = parser.parse_args()
    roots = args.roots
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if args.exclude:
        regions, by_root = training_sets(roots)
    else:
        regions, models = fit(roots)
    results = {}
    for root, masks in regions.items():
        if args.exclude:
            models = exclude(by_root, root)
        results[root.name] = collect(root, masks, models)

    print(json.dumps(results, separators=(",", ":"), allow_nan=False))
