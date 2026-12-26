"""Find visible objects omitted from a normal inventory without altering the photo."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .data import load_normals
from .dim_repetition import moving
from .discontinuity import SurfaceNet
from .dual_inventory import DualInventory
from .moving_types import MovingTypes
from .paired_extent import adjust, lengths
from .patch_balance_results import read
from .surplus_views import project
from .warning_cache import score, verified_masks


def regions(model, im):
    axis = model.axis
    row = np.column_stack(model.detector.locate(im))
    views, grid = axis.rank.observe(im, row, axis.pose.radius, axis.bounds[0])
    sizes = lengths(axis.endpoint, views[None])[0]
    labels = abs(sizes[:, None] - axis.expected).argmin(1)
    ids = np.zeros(im.shape[:2], np.uint8)
    for i, (coords, label) in enumerate(
        zip(adjust(views, grid, sizes), labels, strict=True), 1
    ):
        ids[project(coords, model.surplus.masks[label], ids.shape)] = i
    compact = model.compact
    centers = MovingTypes.locate(compact.search, compact.center, im)
    for i, (x, y, _) in enumerate(centers[:-1], len(labels) + 1):
        cv.circle(ids, (round(x), round(y)), len(compact.template) // 2, i, -1)
    return ids


def encode(image):
    g = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    detail = cv.absdiff(g, cv.GaussianBlur(g, (9, 9), 2))
    return np.dstack((g, cv.convertScaleAbs(detail, alpha=5)))


def prompt(features, ids, hidden=0):
    target = (ids == hidden) & (ids != 0)
    return np.dstack((features, np.uint8((ids > 0) & ~target) * 255)), target.astype(
        "f"
    )


def train_net(images, labels, seed, steps=1100):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = SurfaceNet().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    points = [np.argwhere(ids > 0) for ids in labels]
    data = [encode(im) for im in images]
    n = 64
    for step in range(steps):
        if step == steps * 4 // 5:
            opt.param_groups[0]["lr"] = 0.0006
        batch = []
        for j, k in enumerate(rng.integers(len(images), size=20)):
            hi = np.array(labels[k].shape) - n
            hide = 0
            if len(points[k]) and j % 5:
                a, b = points[k][rng.integers(len(points[k]))]
                y, x = ([a, b] - rng.integers(10, n - 10, 2)).clip(0, hi)
                if j % 3:
                    hide = labels[k][a, b]
            else:
                y, x = rng.integers(hi + 1)
            w = np.s_[y : y + n, x : x + n]
            u, v = prompt(data[k][w], labels[k][w], hide)
            u[:, :, :2] = np.clip(u[:, :, :2] * rng.uniform(0.4, 1.3), 0, 255)
            batch.append((u, v))
        x, y = map(np.stack, zip(*batch, strict=True))
        logits = net(torch.from_numpy(x))
        loss = F.binary_cross_entropy_with_logits(
            logits, F.avg_pool2d(torch.from_numpy(y), 2), pos_weight=torch.tensor(3.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def predict(net, area, image, ids, hidden=0):
    x, target = prompt(encode(image), ids, hidden)
    logits = np.mean(
        [np.rot90(net.raw(np.rot90(x, k).copy()), -k) for k in range(4)], 0
    )
    values = cv.resize(logits, ids.shape[::-1])
    _, labels = cv.connectedComponents(np.uint8((values > 0) & area))
    masses = np.bincount(labels.ravel(), weights=values.ravel())
    masses[0] = 0
    idx = masses.argmax()
    return float(masses[idx]), (labels == idx) & (idx != 0), target > 0


def run(root, cache, seed):
    train, val = (load_normals(root / g / "good") for g in ("train", "validation"))
    model = DualInventory.learn(train, val, seed, check_surplus=True)
    area = moving(train)[1]
    labels = [regions(model, im) for im in train]
    with torch.random.fork_rng(devices=[]):
        net = train_net(train, labels, seed)
    held = []
    for j, im in enumerate(val):
        ids = regions(model, im)
        normal = predict(net, area, im, ids)[0]
        hidden = int(np.unique(ids[ids > 0])[j % len(np.unique(ids[ids > 0]))])
        mass, mask, target = predict(net, area, im, ids, hidden)
        held.append([normal, mass, score(mask, target)])
    limit = max(r[0] for r in held)
    rows = {}
    base = read(Path("normal_parts_trim_live.json.xz"))[str(seed)]
    for key, image, old, truth in verified_masks(root, cache, str(seed), base):
        mass, mask, _ = predict(net, area, image, regions(model, image))
        if mass > limit:
            rows[key] = [mass, score(mask, truth), score(mask & old, truth)]
    return {"held": held, "changes": rows}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    data = run(Path(sys.argv[2]), Path(sys.argv[3]), seed)
    with lzma.open(Path(sys.argv[4]) / f"{seed}.json.xz", "xt") as f:
        json.dump(data, f, allow_nan=False)
