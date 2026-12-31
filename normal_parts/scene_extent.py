"""Learn whether a spatial change affects the whole configuration or one part."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from localization_metrics import load_mask

from .area_landmarks import thumbnail
from .data import read
from .role_vacancy_check import GROUPS


def chroma(images):
    return images.max(-1) - images.min(-1)


def geometry(train):
    values = chroma(train)
    level = (
        cv.threshold(np.uint8(values.reshape(-1, 1) * 255), 0, 1, cv.THRESH_OTSU)[0]
        / 255
    )
    masks = values > level
    coords = np.moveaxis(np.indices(masks.shape[1:], dtype="f"), 0, -1)
    mass = masks.sum((1, 2))
    if not mass.min():
        return None
    center = np.average(coords.reshape(-1, 2), axis=0, weights=masks.sum(0).ravel())
    radius = np.linalg.norm(coords - center, axis=-1)
    rms = np.sqrt((masks * radius**2).sum((1, 2)) / mass)
    scale = np.median(rms)
    if not scale:
        return None
    return level, (coords - center) / scale, np.median(mass)


def describe(points, mass):
    radii = np.linalg.norm(points, axis=1)
    hist = np.bincount(np.minimum((radii * 8).astype(int), 23), minlength=24)
    return np.r_[hist, np.abs(points.sum(0))] / mass


def examples(masks, coords, mass, seed):
    rng = np.random.default_rng(seed)
    xs = []
    ys = []
    for mask in masks:
        pts = coords[mask]
        xs.append(describe(pts, mass))
        ys.append(0)
        for _ in range(3):
            direction = rng.normal(size=2)
            proj = pts @ direction
            local = pts[proj > np.quantile(proj, rng.uniform(0.15, 0.75))]
            scale = rng.uniform(0.25, 0.6)
            small = pts * scale + rng.normal(0, 0.05, 2)
            xs.extend([describe(local, mass), describe(small, mass)])
            ys.extend([0, 1])
    return np.asarray(xs, dtype="f"), np.asarray(ys, dtype="f")


@torch.random.fork_rng(devices=[])
def fit(x, y, seed):
    torch.manual_seed(seed)
    x = torch.from_numpy(x)
    y = torch.from_numpy(y)
    net = nn.Sequential(nn.Linear(x.shape[1], 32), nn.SiLU(), nn.Linear(32, 1))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(300):
        ids = torch.randint(len(x), (128,))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x[ids]).flatten(), y[ids]
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    @torch.no_grad()
    def predict(values):
        return net(torch.as_tensor(values, dtype=torch.float32)).flatten().numpy()

    return predict


def learn(train, val, seed):
    geo = geometry(train)
    if geo is None:
        return None
    level, coords, mass = geo
    masks = chroma(train) > level
    predict = fit(*examples(masks, coords, mass, seed), seed)

    def scores(batch):
        pts = [coords[m] for m in chroma(batch) > level]
        x = np.stack([describe(p, mass) for p in pts])
        return np.stack(
            [
                np.array([np.sqrt((p**2).sum() / max(1, len(p))) for p in pts]),
                predict(x),
                x[:, :24].sum(1),
            ],
            1,
        )

    healthy = scores(val)
    low = healthy[:, 0].min() * 0.75
    high = max(0.0, healthy[:, 1].max())
    empty = healthy[:, 2].min() * 0.1
    return [float(low), float(high), float(empty)], scores


def detect(train, val, tests, seed):
    fitted = learn(train, val, seed)
    if fitted is None:
        return None
    (low, high, empty), scores = fitted
    alarms = {}
    for g, batch in tests.items():
        for i, (r, logit, amount) in enumerate(scores(batch)):
            if r < low or logit > high or amount < empty:
                alarms[g, i] = [float(r), float(logit), float(amount)]
    return [float(low), float(high), float(empty)], alarms


def collect(root, seed, images=None):
    def load(g):
        if images is not None:
            return images[g]
        folder = root / {"train": "train/good", "val": "validation/good"}.get(
            g, "test/" + g
        )
        return np.stack([thumbnail(read(p)) for p in sorted(folder.glob("*.png"))])

    result = detect(load("train"), load("val"), {g: load(g) for g in GROUPS}, seed)
    if result is None:
        return None
    limits, alarms = result
    records = {}
    for g in GROUPS:
        paths = sorted((root / "test" / g).glob("*.png"))
        for i, path in enumerate(paths):
            if (g, i) not in alarms:
                continue
            shape = read(path).shape[:2]
            truth = 0 if g == "good" else int(load_mask(root, g, path, shape).sum())
            records[g + "/" + path.stem] = [truth, shape[0] * shape[1], alarms[g, i]]
    return {"limits": limits, "images": records}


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
