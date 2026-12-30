"""Discover item identities by maximizing variation while conserving normal counts."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch import nn

from localization_metrics import load_mask

from . import material_regions as regions
from .area_landmarks import thumbnail
from .data import read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS

METHODS = ("quantity", "identity", "confirmed", "localized")


def response(im, r):
    k = round(1.5 * r)
    y, x = np.mgrid[-k : k + 1, -k : k + 1]
    d = np.hypot(x, y)
    v = np.exp(-0.5 * ((d - r) / 1.2) ** 2)
    v = np.float32(v / v.sum())
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY) - np.ptp(im, 2)
    a = cv.filter2D(cv.Sobel(gray, -1, 1, 0), -1, np.float32(x * v / r)) + cv.filter2D(
        cv.Sobel(gray, -1, 0, 1), -1, np.float32(y * v / r)
    )
    return a


def peaks(im, m, r):
    a = response(im, r)
    a[~m] = 0
    out = []
    for _ in range(8):
        _, s, _, (x, y) = cv.minMaxLoc(a)
        out.append([s, x, y])
        cv.circle(a, (x, y), round(1.48 * r), 0, -1)
    return np.array(out)


def discover(train):
    labels = regions.discover(np.stack([regions.features(im) for im in train]))
    if labels is None:
        return None
    choices = []
    for j in range(1, labels.max() + 1):
        mask = labels == j
        for r in range(5, round(min(mask.shape) * 0.2)):
            scores = [peaks(im, mask, r)[:2, 0].mean() for im in train[:24]]
            choices.append((float(np.median(scores)), r, j))
    if not choices:
        return None
    score, r, j = max(choices)
    mask = labels == j
    points = np.stack([peaks(im, mask, r) for im in train])
    levels = np.median(points[:, :, 0], 0)
    n = int(np.argmax(-np.diff(levels))) + 1
    if n < 2 or levels[n] > 0.45 * levels[n - 1]:
        return None
    weak = points[:, n - 1, 0].min()
    extra = points[:, n, 0].max()
    if weak <= extra:
        return None
    return mask, r, n, points, float((weak + extra) / 2), score


def describe(im, pt, r):
    y, x = np.indices(im.shape[:2])
    z = im[(x - pt[1]) ** 2 + (y - pt[2]) ** 2 < (0.83 * r) ** 2]
    b, g, red = z.T
    v = np.column_stack(
        [
            z,
            (g - b) / np.maximum(red - b + 0.2, 0.01),
            red - g,
            g - b,
            z / np.maximum(z.sum(1, keepdims=True), 0.1),
        ]
    )
    return np.r_[v.mean(0), v.std(0), np.percentile(v, [5, 25, 75, 95], 0).flatten()]


def descriptors(images, points, n, r):
    return np.stack(
        [
            [describe(im, pt, r) for pt in p[:n]]
            for im, p in zip(images, points, strict=True)
        ]
    )


@torch.random.fork_rng(devices=[])
def learn(train, seed):
    torch.manual_seed(seed)
    x = torch.tensor(train, dtype=torch.float32)
    mu = x.mean((0, 1))
    sd = x.std((0, 1)).clamp_min(0.001)
    net = nn.Sequential(
        nn.Linear(x.shape[-1], 32),
        nn.SiLU(),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    v = (x - mu) / sd
    for _ in range(400):
        p = net(v + 0.12 * torch.randn_like(v)).squeeze(-1).sigmoid()
        # Reward differences between items but penalize changes in the total.
        loss = p.sum(1).var() - 0.65 * p.var()
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def pred(a):
        return (
            net((torch.tensor(a, dtype=x.dtype) - mu) / sd)
            .squeeze(-1)
            .sigmoid()
            .numpy()
        )

    return pred


def inventory(x):
    counts = (x > 0.5).sum(1)
    target = int(np.bincount(counts).argmax())
    return target, int((counts == target).sum())


def surplus(im, pts, n, actual, r):
    m = np.zeros(im.shape[:2], "uint8")
    for _, x, y in pts[n:actual]:
        cv.circle(m, (int(x), int(y)), r, 1, -1)
    for _, x, y in pts[:n]:
        cv.circle(m, (int(x), int(y)), r, 0, -1)
    visible = m * (np.ptp(im, 2) > 0.35)
    return visible if visible.any() else m


def model(train, val, seed):
    found = discover(train)
    if found is None:
        return None
    mask, r, n, points, cut, score = found
    x = descriptors(train, points, n, r)
    predict = learn(x, seed)
    p = predict(x)
    target, correct = inventory(p)
    if not 0 < target < n or correct < 0.98 * len(x):
        return None
    vp = np.stack([peaks(im, mask, r) for im in val])
    v = predict(descriptors(val, vp, n, r))
    if np.any((vp[:, :, 0] > cut).sum(1) != n) or np.any((v > 0.5).sum(1) != target):
        return None
    z = x.reshape(-1, x.shape[-1])
    sd = z.std(0).clip(0.001)
    classes = p.flatten() > 0.5
    cv.setRNGSeed(seed)
    _, ids, _ = cv.kmeans(
        z.astype("f"), 2, None, (3, 100, 1e-5), 10, cv.KMEANS_PP_CENTERS
    )
    baseline = inventory(ids.reshape(-1, n))[1]

    def infer(im):
        pts = peaks(im, mask, r)
        actual = int((pts[:, 0] > cut).sum())
        query = np.stack([describe(im, pt, r) for pt in pts[:n]])
        probs = predict(query)
        types = probs > 0.5
        marked = mask.astype("uint8")
        empty = np.zeros_like(marked)
        quantity = marked if actual != n else empty
        local_quantity = surplus(im, pts, n, actual, r) if actual > n else quantity
        if types.sum() == target:
            return quantity, empty, quantity, local_quantity
        nearest = cdist(query / sd, z / sd).argsort(1)[:, :15]
        votes = np.mean(classes[nearest] == types[:, None], 1)
        # A mixed group requires stronger evidence before implicating individual items.
        mixed = 0 < types.sum() < n
        confirmed = (
            np.min(votes) >= (1 if mixed else 0.9) and np.min(abs(probs - 0.5)) > 0.45
        )
        if not confirmed:
            return quantity, marked, quantity, local_quantity
        local = marked
        if mixed and actual == n:
            local = empty.copy()
            for (_, u, w), chosen in zip(pts[:n], types, strict=True):
                if chosen == (types.sum() > target):
                    cv.circle(local, (int(u), int(w)), r, 1, -1)
        return quantity, marked, marked, local

    return infer, {
        "area": int(mask.sum()),
        "radius": r,
        "items": n,
        "threshold": cut,
        "response": score,
        "target": target,
        "consistent": correct,
        "cluster_consistent": baseline,
        "train": len(train),
        "val": len(val),
    }


def collect(root, seed, images=None):
    def load(g):
        if images is not None:
            return images[g]
        folder = root / {"train": "train/good", "val": "validation/good"}.get(
            g, "test/" + g
        )
        return np.stack([thumbnail(read(p)) for p in sorted(folder.glob("*.png"))])

    train = load("train")
    if regions.discover(np.stack([regions.features(im) for im in train[:24]])) is None:
        return None
    fitted = model(train, load("val"), seed)
    if fitted is None:
        return None
    infer, record = fitted
    records = {}
    for g in GROUPS:
        paths = sorted((root / "test" / g).glob("*.png"))
        for path, im in zip(paths, load(g), strict=True):
            opts = infer(im)
            if not any(m.any() for m in opts):
                continue
            shape = read(path).shape[:2]
            truth = (
                np.zeros(shape, bool)
                if g == "good"
                else load_mask(root, g, path, shape)
            )
            records[g + "/" + path.stem] = [
                int(truth.sum()),
                [
                    count(
                        cv.resize(m, shape[::-1], interpolation=cv.INTER_NEAREST) > 0,
                        truth,
                    )[1:]
                    for m in opts
                ],
            ]
    record["images"] = records
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps({p.name: collect(p, args.seed) for p in args.roots}, allow_nan=False)
    )
