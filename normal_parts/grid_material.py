"""Use normal colors and synthetic region separation to distinguish stains from extra items."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from localization_metrics import load_mask

from .grid_instances import GROUPS, count, lattice, read, sections, thumbnail

METHODS = ("pixel", "object", "classified")


def bins(im):
    b, g, r = cv.split(im.astype(np.int32) // 4)
    return (b * 64 + g) * 64 + r


def inside(im, xy, margin):
    m = np.zeros(im.shape[:2], "B")
    for l, t, r, b in sections(im, xy)[0]:
        m[t + margin : b - margin, l + margin : r - margin] = 1
    return m > 0


def separation(body, mark):
    valid = cv.morphologyEx(np.uint8(body & ~mark), cv.MORPH_OPEN, np.ones((2, 2), "B"))
    dist = cv.distanceTransform(1 - valid, cv.DIST_L2, 5)
    return np.minimum(np.percentile(dist[mark], [10, 25, 50, 75, 90]), 30)


def examples(train, xy, seed):
    rng = np.random.default_rng(seed)
    features = []
    labels = []
    for im in train:
        cells = sections(im, xy)[0]
        for j in rng.choice(len(cells), 4, replace=False):
            l, t, r, b = cells[j]
            body = np.ptp(im[t + 3 : b - 3, l + 3 : r - 3], 2) > 80
            y, x = np.where(body)
            if len(y) < 30:
                continue
            v, u = np.indices(body.shape)
            k = rng.integers(len(y))
            mark = body & ((v - y[k]) ** 2 + (u - x[k]) ** 2 < rng.uniform(2, 9) ** 2)
            if mark.sum() > 4 and (body & ~mark).sum() > len(y) * 0.25:
                features.append(separation(body, mark))
                labels.append(0)
            shifted = np.zeros_like(body)
            dy, dx = np.rint(
                rng.uniform(0, body.shape) - np.array([y.mean(), x.mean()])
            ).astype(int)
            yy, xx = y + dy, x + dx
            inside = (yy >= 0) & (yy < body.shape[0]) & (xx >= 0) & (xx < body.shape[1])
            shifted[yy[inside], xx[inside]] = 1
            if shifted.sum() > 50 and not (body & shifted).any():
                features.append(separation(body, shifted))
                labels.append(1)
    return np.array(features), np.array(labels)


@torch.random.fork_rng(devices=[])
def network(data, seed):
    torch.manual_seed(seed)
    x, y = [torch.tensor(t, dtype=torch.float32) for t in data]
    nn = torch.nn
    model = nn.Sequential(nn.Linear(5, 16), nn.ReLU(), nn.Linear(16, 1))
    opt = torch.optim.Adam(model.parameters(), lr=0.025)
    for _ in range(220):
        loss = nn.functional.binary_cross_entropy_with_logits(model(x / 10)[:, 0], y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def probability(model, im, z, cell):
    l, t, r, b = cell
    region = np.s_[t + 3 : b - 3, l + 3 : r - 3]
    f = separation((np.ptp(im[region], 2) > 80) & (z[region] < 5), z[region] > 7)
    return float(
        model(torch.tensor(f, dtype=torch.float32) / 10).detach().sigmoid().item()
    )


def outline(p, z):
    bg = np.median(p.reshape(-1, 3), 0)
    valid = (np.ptp(p, 2) > 80) & (z < 5)
    fg = (np.abs(p.astype("f") - bg).max(2) > 11) & ~valid
    clean = cv.morphologyEx(fg.astype("B"), cv.MORPH_OPEN, np.ones((3, 3), "B"))
    marker = z > 7
    if not marker.any():
        return marker
    clean[marker] = 1
    n, lab, _, _ = cv.connectedComponentsWithStats(clean)
    k = np.bincount(lab[marker], minlength=n)[1:].argmax() + 1
    body = (lab == k) | marker
    return cv.morphologyEx(body.astype("B"), cv.MORPH_CLOSE, np.ones((5, 5), "B")) > 0


def fit(train, val, seed):
    xy = lattice(train.mean(0), 15, 20)
    if xy is None or any(
        a[0] < 8 or a[-1] >= length - 8 or np.diff(a).min() < 30
        for a, length in zip(xy, train.shape[1:3][::-1], strict=True)
    ):
        return None
    hist = np.zeros(64**3, np.int64)
    for im in train:
        hist += np.bincount(bins(im)[inside(im, xy, 4)], minlength=len(hist))
    distances = (
        distance_transform_edt(hist.reshape(64, 64, 64) < 3).astype("f").ravel() * 4
    )

    def signal(im):
        z = distances[bins(im)] * inside(im, xy, 4)
        return z, cv.blur(z, (3, 3))

    limit = max(11.0, max(float(signal(im)[1].max()) for im in [*train, *val]))
    data = examples(train, xy, seed)
    if len(np.unique(data[1])) != 2:
        return None
    model = network(data, seed)

    def infer(im, raw):
        z, blur = signal(im)
        y, x = np.unravel_index(blur.argmax(), blur.shape)
        if blur[y, x] <= limit:
            return None
        cell = next(
            (c for c in sections(im, xy)[0] if c[0] < x < c[2] and c[1] < y < c[3]),
            None,
        )
        if cell is None:
            return None
        l, t, r, b = cell
        region = np.s_[2 * t + 7 : 2 * b - 7, 2 * l + 7 : 2 * r - 7]
        raw = cv.resize(
            raw, (2 * im.shape[1], 2 * im.shape[0]), interpolation=cv.INTER_AREA
        )
        crop = cv.resize(z, raw.shape[1::-1])[region]
        pred = np.zeros((2, *raw.shape[:2]), "B")
        pred[0][region] = crop > 11
        pred[1][region] = outline(raw[region], crop)
        return float(blur[y, x]), probability(model, im, z, cell), pred

    return infer, limit, np.bincount(data[1]).tolist()


def collect(root, seed, train=None, images=None):
    def paths(g):
        folder = root / {"train": "train/good", "val": "validation/good"}.get(
            g, "test/" + g
        )
        return sorted(folder.glob("*.png"))

    if train is None:
        train = np.stack([thumbnail(read(p)) for p in paths("train")])
    if lattice(train.mean(0), 0.07, 5) is None:
        return None

    def load(g):
        if images is not None:
            return images[g]
        result = []
        for p in paths(g):
            im = read(p)
            result.append(
                cv.resize(
                    im,
                    None,
                    fx=320 / max(im.shape[:2]),
                    fy=320 / max(im.shape[:2]),
                    interpolation=cv.INTER_AREA,
                )
            )
        return np.stack(result)

    fitted = fit(load("train"), load("val"), seed)
    if fitted is None:
        return None

    infer, limit, counts = fitted
    records = {}
    for g in GROUPS:
        for path, im in zip(paths(g), load(g), strict=True):
            raw = read(path)
            result = infer(im, raw)
            if result is None:
                continue
            peak, score, opts = result
            shape = raw.shape[:2]
            truth = (
                np.zeros(shape, bool)
                if g == "good"
                else load_mask(root, g, path, shape)
            )
            masks = [
                cv.resize(m, shape[::-1], interpolation=cv.INTER_NEAREST) > 0
                for m in opts
            ]
            records[g + "/" + path.stem] = [
                peak,
                score,
                int(truth.sum()),
                [count(m, truth)[1:] for m in masks],
            ]
    return {"limit": limit, "examples": counts, "images": records}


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
