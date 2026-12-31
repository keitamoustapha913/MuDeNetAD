"""Reconstruct missing length counts from incomplete normal inventories."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from localization_metrics import load_mask

from . import extent_sets as ext
from . import site_short_pair as short
from .data import read
from .length_completion import discover_sizes, groups
from .logical_scan_check import count
from .mobile_partners import width
from .mobile_truncated import projection, visible_piece
from .role_vacancy_check import GROUPS
from .site_end_pair import ends
from .site_inventory_evidence import align, contrast


@torch.random.fork_rng(devices=[])
def learn(sets, classes, seed):
    if not sets or classes < 2:
        return None
    n = int(np.bincount(list(map(len, sets))).argmax())
    stable = [row for row in sets if len(row) == n]
    if n < 2 or len(stable) < max(12, 0.6 * len(sets)):
        return None
    torch.manual_seed(seed)
    codes = nn.functional.one_hot(torch.tensor(stable), classes).float()
    net = nn.Sequential(nn.Linear(classes, 32), nn.SiLU(), nn.Linear(32, classes))
    opt = torch.optim.Adam(net.parameters(), lr=0.025)
    for _ in range(250):
        keep = torch.rand(len(stable), n, 1) < torch.rand(len(stable), 1, 1)
        visible = (codes * keep).sum(1)
        loss = nn.functional.mse_loss(net(visible), codes.sum(1) - visible)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), n, len(stable)


@torch.no_grad()
def missing(model, counts):
    return model(torch.tensor(counts, dtype=torch.float32)).clamp_min(0).numpy()


def fragments(view, z, span, n, limit):
    found = []
    live = z.copy()
    for _ in range(n):
        score, ids = short.support(view, live, round(0.65 * span))
        if ids is None or score <= max(1.0, 0.5 * limit):
            break
        found.append(ids)
        center = np.median(view[0][ids, 2:4], axis=0)
        live[np.linalg.norm(view[0][:, 2:4] - center, axis=1) < span] = -100
    return found


def position_reference(rows, sizes):
    points = np.array(
        [np.median(r[ids, 2:4], axis=0) for r in rows for _, ids in groups(r, sizes)]
    )
    if not len(points):
        return None
    center = np.median(points, axis=0)
    spread = np.median(abs(points - center), axis=0).clip(1)
    bound = float(
        np.quantile(np.linalg.norm((points - center) / spread, axis=1), 0.975)
    )
    return center, spread, bound


def observed(rows, sizes, span, centers, reference=None):
    items = groups(rows, sizes, levels=2)
    counts = np.zeros(len(sizes), int)
    for k, ids in items:
        point = np.median(rows[ids, 2:4], axis=0)
        if reference is not None:
            center, spread, bound = reference
            if np.linalg.norm((point - center) / spread) > bound:
                continue
        if all(np.linalg.norm(point - c) > span for c in centers):
            counts[k] += 1
    return counts


@torch.no_grad()
def measure(view, net, span):
    if not len(view[0]):
        return 0.0, None
    z = net(torch.from_numpy(ends(view)[:, :, :, :12])).flatten().numpy()
    return float(contrast(view, z, span)), z


def masks(image, rows, view, z, model, sizes, span, limit, reference):
    net, n, _ = model
    found = fragments(view, z, span, n, limit)
    if not found:
        return None
    centers = [np.median(view[0][ids, 2:4], axis=0) for ids in found]
    counts = observed(rows, sizes, span, centers)
    expected = missing(net, counts)
    refine = align(image)

    def draw(stop, selected):
        return np.logical_or.reduce(
            [
                projection(view, ids, stop, span, image.shape[:2], refine)
                for ids in selected
            ]
        )

    def complete(seen, prediction, selected):
        if max(prediction) < 0.5 and seen.sum() >= n:
            return visible_piece(image, view, found[0], span)
        plausible = sizes[prediction >= 0.5]
        stop = plausible.max() if len(plausible) else sizes[np.argmax(prediction)]
        return draw(stop, selected)

    raw = complete(counts, expected, found)
    seen = observed(rows, sizes, span, centers[:1], reference)
    prediction = missing(net, seen)
    selected = found[: max(1, n - int(seen.sum()))]
    return (
        seen.tolist(),
        prediction.tolist(),
        (raw, complete(seen, prediction, found), complete(seen, prediction, selected)),
    )


def fit_normal(images, validation, seeds=(42, 7)):
    rows = [ext.proposals(im) for im in images]
    sizes = discover_sizes(rows)
    if sizes is None:
        return None
    train = [ext.crops(im, r, min(sizes)) for im, r in zip(images, rows, strict=True)]
    examples = [p for v in train if (p := ext.examples(v, sizes)) is not None]
    if not examples or not any(len(p[1]) for p in examples):
        return None
    _, span = width(train, sizes)
    if not 0 < span < min(sizes):
        return None
    sets = [[k for k, _ in groups(r, sizes)] for r in rows]
    reference = position_reference(rows, sizes)
    if reference is None:
        return None
    views = [short.observe(im, min(sizes)) for im in images]
    validation = [short.observe(im, min(sizes)) for im in validation]
    models = {}
    records = {"sizes": sizes.tolist(), "width": span, "total": len(train)}
    records["position"] = [reference[0].tolist(), reference[1].tolist(), reference[2]]
    for seed in seeds:
        model = learn(sets, len(sizes), seed)
        detector = short.learn(train, views, sizes, ext.learn(examples, seed), seed)
        if model is None or detector is None:
            return None
        models[seed] = model, detector
        limit = max(measure(v, detector, span)[0] for v in views + validation)
        records[seed] = {
            "count": model[1],
            "stable": model[2],
            "limit": limit,
            "images": {},
        }
    return models, records, sizes, span, reference


def collect(root):
    images = [read(p) for p in sorted(root.glob("train/good/*.png"))[::3]]
    validation = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    fitted = fit_normal(images, validation)
    if fitted is None:
        return None
    models, records, sizes, span, reference = fitted
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            view = short.observe(im, min(sizes))
            for seed, (model, detector) in models.items():
                score, z = measure(view, detector, span)
                limit = records[seed]["limit"]
                if score <= limit:
                    continue
                result = masks(
                    im, ext.proposals(im), view, z, model, sizes, span, limit, reference
                )
                if result is None:
                    continue
                seen, expected, options = result
                truth = (
                    np.zeros_like(options[0])
                    if group == "good"
                    else load_mask(root, group, path, im.shape[:2])
                )
                records[seed]["images"][group + "/" + path.stem] = [
                    score,
                    int(truth.sum()),
                    [count(m, truth)[1:] for m in options],
                    seen,
                    expected,
                ]
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))
