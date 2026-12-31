"""Verify conflicting length observations with aligned normal appearance."""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from localization_metrics import load_mask

from . import extent_sets as ext
from .data import read
from .length_completion import contexts, discover_sizes, groups, learn
from .logical_scan_check import count
from .mobile_partners import width
from .role_vacancy_check import GROUPS


def coordinates(rows):
    axis = np.stack([np.cos(rows[:, 4]), np.sin(rows[:, 4])], 1)
    origin = rows[:, 2:4] - rows[:, :1] * axis / 2
    return origin, axis


def crop(g, origin, axis, span):
    y, x = np.mgrid[-0.30:0.30:17j, -0.1:1.65:60j]
    grid = origin[:, None, None] + span * (
        x[..., None] * axis[:, None, None]
        + y[..., None] * axis[:, None, None, ::-1] * [1, -1]
    )
    return cv.remap(
        g, grid.reshape(-1, 60, 2).astype("f"), None, cv.INTER_LINEAR
    ).reshape(len(origin), 17, 60)


def bank_for(images, rows, sizes, inventory):
    bank = [[] for _ in sizes]
    for im, r in zip(images, rows, strict=True):
        items = groups(r, sizes)
        if tuple(sorted(k for k, _ in items)) != inventory:
            continue
        g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        for k, ids in items:
            oriented = np.repeat(r[ids], 2, 0)
            oriented[1::2, 4] += np.pi
            origin, axis = coordinates(oriented)
            patches = crop(g, origin, axis, min(sizes))
            wide = patches[:, [4, 5, 11, 12], 5:9].mean((1, 2))
            bank[k].extend(patches[wide > wide[np.arange(len(wide)) ^ 1]])
    return [np.stack(v) for v in bank] if all(bank) else None


@torch.random.fork_rng(devices=[])
def fit(bank, seed):
    torch.manual_seed(seed)
    x = torch.tensor(np.concatenate(bank), dtype=torch.float32)[:, None] / 128 - 1
    y = torch.tensor(np.repeat(np.arange(len(bank)), [len(q) for q in bank]))

    net = nn.Sequential(
        nn.Conv2d(1, 8, 3, 2, 1),
        nn.SiLU(),
        nn.Conv2d(8, 12, 3, 2, 1),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(12 * 5 * 15, len(bank)),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(220):
        ix = torch.randint(len(y), (64,))
        loss = nn.functional.cross_entropy(
            net(x[ix] + torch.randn_like(x[ix]) * 0.06), y[ix]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def poses_for(rows, sizes):
    r = np.repeat(rows, 2, axis=0)
    r[1::2, 4] += np.pi
    origin, axis = coordinates(r)
    a, b = np.mgrid[-2:3, -4:5].reshape(2, -1)
    theta = r[:, 4, None] + a * 0.06
    rot = np.stack([np.cos(theta), np.sin(theta)], 2)
    orig = origin[:, None] + axis[:, None, ::-1] * [1, -1] * b[:, None] * (
        sizes.min() / 17
    )
    return orig.reshape(-1, 2), rot.reshape(-1, 2)


def align(g, rows, sizes, reference):
    origin, axis = poses_for(rows, sizes)
    patches = crop(g, origin, axis, sizes.min())
    diff = np.minimum(
        abs(patches[:, None, 3:14, 1:54].astype("f") - reference[:, 3:14, 1:54]), 80
    )
    sim = 1 - diff.mean((2, 3)) / 80
    j = sim.max(1).argmax()
    return sim.max(0), origin[j], axis[j], patches[j]


def render(poses, sizes, labels, targets, span, shape):
    mask = np.zeros(shape, "B")
    for (_, origin, axis, _), k, target in zip(poses, labels, targets, strict=True):
        if k == target:
            continue
        side = axis[::-1] * [1, -1] * span / 2
        points = [
            origin + axis * sizes[j] + sign * side
            for sign in (-1, 1)
            for j in (k, target)
        ]
        cv.fillConvexPoly(mask, cv.convexHull(np.rint(points).astype("i")), 1)
    return mask > 0


@torch.no_grad()
def measure(image, rows, sizes, reference, models, span):
    items = groups(rows, sizes, levels=2)
    if not items or not any(len(items) == n for _, n, _ in models.values()):
        return {}
    labels = [k for k, _ in items]
    x, _ = contexts(labels, len(sizes))
    results = {}
    poses = None
    for seed, (net, n, verify) in models.items():
        if len(items) != n:
            continue
        targets = net(x).argmax(1).tolist()
        if targets == labels:
            continue
        if poses is None:
            g = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
            poses = [align(g, rows[ids], sizes, reference) for _, ids in items]
            centers = np.array(
                [
                    o + a * sizes[k] / 2
                    for (_, o, a, _), k in zip(poses, labels, strict=True)
                ]
            )
            distances = np.linalg.norm(centers[:, None] - centers, axis=-1)
            if (distances[np.triu_indices(n, 1)] < 0.32 * sizes.min()).any():
                return {}
        similarities = np.stack([q[0] for q in poses])
        patches = (
            torch.tensor(np.stack([q[-1] for q in poses]), dtype=torch.float32)[:, None]
            / 128
            - 1
        )
        prob = verify(patches).softmax(1).numpy()
        confidence = similarities.max(1)

        def score(values):
            if not np.array_equal(values.argmax(1), labels):
                return 0.0
            return float(values.max(1).min())

        scores = [
            float(confidence.min()),
            score(similarities),
            score(prob * confidence[:, None]),
        ]
        results[seed] = (
            scores,
            render(poses, sizes, labels, targets, span, image.shape[:2]),
        )
    return results


def fit_normal(images, validation, seeds=(42, 7)):
    sizes = discover_sizes([ext.proposals(im) for im in images])
    if sizes is None:
        return None
    rows = [ext.proposals(im, min_ratio=1.65) for im in images]
    sets = [sorted(k for k, _ in groups(r, sizes)) for r in rows]
    inventory = Counter(map(tuple, sets)).most_common(1)[0][0]
    if len(inventory) < 2:
        return None
    bank = bank_for(images, rows, sizes, inventory)
    if bank is None:
        return None
    reference = np.stack([np.median(b, axis=0) for b in bank]).astype("f")
    _, span = width(
        [ext.crops(im, r, sizes.min()) for im, r in zip(images, rows, strict=True)],
        sizes,
    )
    if not 0 < span < min(sizes):
        return None
    models = {}
    for seed in seeds:
        learned = learn(sets, len(sizes), seed)
        if learned is None:
            return None
        net, n, _ = learned
        models[str(seed)] = (net, n, fit(bank, seed))
    limits = {s: np.zeros(3) for s in models}

    def evaluate(im, r):
        return measure(im, r, sizes, reference, models, span)

    for im, r in zip(images, rows, strict=True):
        for s, (scores, _) in evaluate(im, r).items():
            limits[s] = np.maximum(limits[s], scores)
    for im in validation:
        for s, (scores, _) in evaluate(im, ext.proposals(im, min_ratio=1.65)).items():
            limits[s] = np.maximum(limits[s], scores)
    records = {"sizes": sizes.tolist(), "width": span, "inventory": inventory}
    for seed in models:
        records[seed] = {"limits": limits[seed].tolist(), "images": {}}
    return evaluate, limits, records


def collect(root):
    images = [read(p) for p in sorted(root.glob("train/good/*.png"))[::3]]
    validation = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    fitted = fit_normal(images, validation)
    if fitted is None:
        return None
    evaluate, limits, records = fitted
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            results = evaluate(im, ext.proposals(im, min_ratio=1.65))
            for s, (scores, pred) in results.items():
                if not np.any(scores > limits[s]):
                    continue
                truth = (
                    np.zeros_like(pred)
                    if group == "good"
                    else load_mask(root, group, path, im.shape[:2])
                )
                records[s]["images"][group + "/" + path.stem] = [
                    scores,
                    *count(pred, truth),
                ]
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))
