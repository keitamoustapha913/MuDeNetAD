"""Identify individually plausible parts that contradict their surroundings."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn

from localization_metrics import load_mask

from .area_landmarks import thumbnail
from .data import read
from .landmark_targets import correspondence
from .logical_scan_check import count
from .role_vacancy_check import GROUPS
from .shared_completion_check import locate


def regions(image, points, radius):
    y, x = np.indices(image.shape[:2])
    xy = np.stack([x, y], 2) + 0.5
    scale = np.array(image.shape[1::-1]) / np.rint(
        np.array(image.shape[1::-1]) * 640 / max(image.shape[:2])
    )
    distances = cdist(xy.reshape(-1, 2), points * scale)
    ids = np.where(distances.min(1) <= 1.25 * radius, distances.argmin(1), len(points))
    bins = np.minimum((image * 4).astype(int), 3) @ np.array([1, 4, 16])
    hist = np.bincount(
        (ids * 64 + bins.ravel())[
            (distances.min(1) <= radius * 0.4) | (ids == len(points))
        ],
        minlength=(len(points) + 1) * 64,
    ).reshape(-1, 64)
    hist = hist / np.maximum(1, hist.sum(1, keepdims=True))
    return np.sqrt(hist).astype("f")


def features(images, points, radius, centers):
    return np.stack(
        [
            regions(im, a[linear_sum_assignment(cdist(centers, a))[1]], radius)
            for im, a in zip(images, points, strict=True)
        ]
    )


@torch.random.fork_rng(devices=[])
def fit(train, seed):
    torch.manual_seed(seed)
    x = torch.tensor(train)
    n, k, d = x.shape
    origin = x.mean(0)
    x = x - origin
    # Every source predicts all target histograms.
    net = nn.Sequential(
        nn.Linear(d + k, 96),
        nn.SiLU(),
        nn.Linear(96, 64),
        nn.SiLU(),
        nn.Linear(64, k * d),
        nn.Unflatten(1, (k, d)),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    codes = torch.eye(k)
    for _ in range(500):
        idx = torch.randint(n, (128,))
        src = torch.randint(k, (128,))
        output = net(torch.cat([x[idx, src], codes[src]], 1))
        loss = ((output - x[idx]).square().sum(2) * (1 - codes[src])).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def predict(values):
        centered = torch.tensor(values) - origin
        z = torch.cat([centered, codes.expand(len(values), -1, -1)], 2)
        return net(z.flatten(0, 1)).reshape(-1, k, k, d).numpy() + origin.numpy()

    return predict


METHODS = ("nearest", "neural", "envelope")


def losses(predict, x):
    return ((predict(x) - x[:, None]) ** 2).sum(-1)


def gains(train, val, predict):
    base = ((val - train.mean(0)) ** 2).sum(-1).mean(0)
    return 1 - losses(predict, val).mean(0) / base.clip(1e-8)


def roles(gain):
    return np.flatnonzero((gain[:-1, -1] > 0.5) & (gain[-1, :-1] > 0.5))


def support(train, val, keys, queries):
    # Estimate the pixels whose appearance can be predicted from a local role.
    idx = cdist(queries, keys).argsort(1)[:, :16]
    estimate = np.stack([train[j].mean(0) for j in idx])
    var = ((val - train.mean(0)) ** 2).sum(-1).mean(0)
    error = ((val - estimate) ** 2).sum(-1).mean(0)
    return (error < 0.5 * var) & (var > 0.005)


def distances(train, x, r, target=-1):
    a = x[:, [r, target]]
    b = train[:, [r, target]]
    separate = np.stack([cdist(a[:, j], b[:, j]).min(1) for j in (0, 1)], 1)
    joint = cdist(a.reshape(len(a), -1), b.reshape(len(b), -1)).min(1)
    return separate, joint


def alarms(train, val, x, r, val_loss, test_loss, target=-1):
    separate, joint = distances(train, x, r, target)
    ref, base = distances(train, val, r, target)
    plausible = (separate <= ref.max(0)).all(1)
    high = test_loss > val_loss.max(0)
    incompatible = high[:, r, target] & high[:, target, r]
    return np.column_stack([plausible & (joint > base.max()), plausible & incompatible])


def outline(support, center, radius, shape):
    y, x = np.indices(support.shape)
    local = (x + 0.5 - center[0]) ** 2 + (y + 0.5 - center[1]) ** 2 <= radius**2
    raw = np.uint8(support | local)
    hull = raw.copy()
    if raw.any():
        cv.fillConvexPoly(hull, cv.convexHull(cv.findNonZero(raw)), 1)
    return [
        cv.resize(mask, shape[::-1], interpolation=cv.INTER_NEAREST) > 0
        for mask in (raw, hull)
    ]


def collect(root, d, seed, images=None):
    if images is None:
        images = {}
        for g in ("train", "val", *GROUPS):
            folder = root / {"train": "train/good", "val": "validation/good"}.get(
                g, "test/" + g
            )
            images[g] = np.stack(
                [thumbnail(read(p)) for p in sorted(folder.glob("*.png"))]
            )
    centers = correspondence(d["train"][:, :-1, :2]).mean(0)
    radius = float(d["radius"])

    def describe(g):
        return features(images[g], d[g][:, :-1, :2], radius, centers)

    train, val = describe("train"), describe("val")
    predict = fit(train, seed)
    gain = gains(train, val, predict)
    rng = np.random.default_rng(seed)
    shuffled = train.copy()
    shuffled[:, -1] = train[rng.permutation(len(train)), -1]
    control = gains(train, val, fit(shuffled, seed))

    def strength(g):
        return np.minimum(g[:-1, -1], g[-1, :-1]).tolist()

    record = {"gain": strength(gain), "shuffled": strength(control), "images": {}}
    selected = roles(gain)
    if not len(selected):
        return record
    val_loss = losses(predict, val)
    supports = {
        r: support(images["train"], images["val"], train[:, r], val[:, r])
        for r in selected
    }
    for g in GROUPS:
        values = describe(g)
        loss = losses(predict, values)
        flags = {r: alarms(train, val, values, r, val_loss, loss) for r in selected}
        paths = sorted((root / "test" / g).glob("*.png"))
        for j, (path, a) in enumerate(zip(paths, d[g], strict=True)):
            if not any(flag[j].any() for flag in flags.values()):
                continue
            shape = read(path).shape[:2]
            coords = a[:-1, :2]
            points = coords[linear_sum_assignment(cdist(centers, coords))[1]]
            masks = np.zeros((len(METHODS), *shape), bool)
            for r, flag in flags.items():
                center = points[r] * np.array(images[g].shape[2:0:-1]) / shape[::-1]
                raw, hull = outline(supports[r], center, radius, shape)
                if flag[j, 0]:
                    masks[0] |= raw
                if flag[j, 1]:
                    masks[1] |= raw
                    masks[2] |= hull
            truth = (
                np.zeros(shape, bool)
                if g == "good"
                else load_mask(root, g, path, shape)
            )
            record["images"][g + "/" + path.stem] = [
                int(truth.sum()),
                [count(m, truth)[1:] for m in masks],
            ]
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {p.name: collect(p, locate(p, args.seed), args.seed) for p in args.roots},
            allow_nan=False,
        )
    )
