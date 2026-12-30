"""Discover co-occurring lengths and outline violations at the free ends."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import extent_sets as ext
from . import site_end_pair as pair
from .data import read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS
from .site_contour_inventory import locate


def relation(rows):
    modes = ext.modes(rows)
    if len(modes) != 2:
        return None
    sizes = np.array(
        [
            np.median(np.concatenate([r[abs(r[:, 0] / m - 1) < 0.06, 0] for r in rows]))
            for m in modes
        ]
    )
    pairs = [locate(r, sizes) for r in rows]
    valid = [
        p
        for p in pairs
        if p is not None
        and np.linalg.norm(np.diff(p.mean(1), axis=0)) > 0.32 * sizes.min()
    ]
    if len(valid) < max(12, 0.7 * len(rows)):
        return None
    return sizes, len(valid)


def width(views, sizes):
    profiles = []
    for rows, _, _, x in views:
        ok = abs(rows[:, :1] / sizes - 1).min(1) < 0.05
        # Central transverse sections avoid the wider attachment.
        for crop, length in zip(x[ok], rows[ok, 0], strict=True):
            i = 4 + round(12 * length / sizes.min())
            profiles.append(crop[:, i - 2 : i + 3].mean(1))
    profile = np.median(profiles, axis=0)

    def span(level):
        left = right = 9
        if profile[9] <= level:
            return 0.0
        while left and profile[left - 1] > level:
            left -= 1
        while right + 1 < len(profile) and profile[right + 1] > level:
            right += 1
        return float((right - left + 1) * sizes.min() / 24)

    core = span((profile[9] + np.median(profile[[0, 1, -2, -1]])) / 2)
    floor = max(profile[:9].min(), profile[10:].min())
    return core, max(core, span(floor + 0.2 * (profile[9] - floor)))


@torch.no_grad()
def proposals(view, net, sizes):
    rows = view[0][::2]
    if not len(rows) or locate(rows, sizes) is not None:
        return 0.0, None
    logits = net(torch.from_numpy(pair.ends(view))).flatten().numpy()
    return pair.duplicate(view, logits, sizes)


def outline(view, ids, sizes, span, shape, weights):
    rows, start, direction, _ = view
    mask = np.zeros(shape, "B")
    for index in ids:
        i = index + int(weights[index + 1] > weights[index])
        end = start + direction * rows[:, :1]
        nearby = (np.linalg.norm(start - start[i], axis=1) < 0.12 * min(sizes)) & (
            np.linalg.norm(end - end[i], axis=1) < 0.12 * min(sizes)
        )
        origin = np.median(start[nearby], axis=0)
        axis = np.median(direction[nearby], axis=0)
        axis /= np.linalg.norm(axis)
        side = axis[::-1] * [1, -1] * span / 2
        corners = [
            origin + axis * t + sg * side
            for t, sg in [(sizes[0], 1), (sizes[1], 1), (sizes[1], -1), (sizes[0], -1)]
        ]
        cv.fillConvexPoly(mask, np.rint(corners).astype("i"), 1)
    return mask > 0


def training_views(root):
    images = [read(p) for p in sorted(root.glob("train/good/*.png"))[::3]]
    rows = [ext.proposals(im) for im in images]
    result = relation(rows)
    if result is None:
        return None
    sizes, n = result
    train = [ext.crops(im, r, min(sizes)) for im, r in zip(images, rows, strict=True)]
    examples = [p for v in train if (p := ext.examples(v, sizes)) is not None]
    if not examples or not any(len(p[1]) for p in examples):
        return None
    core, span = width(train, sizes)
    if not 0 < core <= span < min(sizes):
        return None

    return images, sizes, n, train, examples, core, span


def collect(root):
    fitted = training_views(root)
    if fitted is None:
        return None
    _, sizes, n, train, examples, core, span = fitted

    def observe(im):
        return ext.crops(im, ext.proposals(im), min(sizes))

    valid = [observe(read(p)) for p in sorted(root.glob("validation/good/*.png"))]
    models = {}
    records = {
        "sizes": sizes.tolist(),
        "core": core,
        "width": span,
        "paired": n,
        "total": len(train),
    }
    for seed in (42, 7):
        net = pair.learn(train, sizes, seed)
        if net is None:
            return None
        models[seed] = net, ext.learn(examples, seed)
        limit = max(float(proposals(v, net, sizes)[0]) for v in train + valid)
        records[seed] = {"limit": limit, "images": {}}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            view = observe(im)
            for seed, (net, forward) in models.items():
                score, ids = proposals(view, net, sizes)
                if score <= records[seed]["limit"]:
                    continue
                x = view[3]
                with torch.no_grad():
                    learned = (
                        forward(torch.from_numpy(x[:, None, :, :20])).flatten().numpy()
                    )
                masks = [
                    outline(view, ids, sizes, diameter, im.shape[:2], w)
                    for diameter, w in (
                        (span, x[:, :, 5:9].mean((1, 2))),
                        (core, learned),
                        (span, learned),
                    )
                ]
                truth = (
                    np.zeros_like(masks[0])
                    if group == "good"
                    else load_mask(root, group, path, im.shape[:2])
                )
                records[seed]["images"][group + "/" + path.stem] = [
                    float(score),
                    int(truth.sum()),
                    [count(m, truth)[1:] for m in masks],
                ]
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))
