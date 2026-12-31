"""Learn whether a texture change affects one material or a pair of adjacent materials."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from localization_metrics import load_mask

from . import material_regions as regions
from .area_landmarks import thumbnail
from .data import read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS

METHODS = ("single", "mixture", "both", "interior")


def texture(im, shape):
    z = im.astype("f") / 255
    gray = cv.cvtColor(z, cv.COLOR_BGR2GRAY)
    out = [z, gray, np.ptp(z, axis=2)]
    for r in (0.7, 1.5, 3, 6):
        b = cv.GaussianBlur(gray, (0, 0), r)
        out.append(np.abs(gray - b))
        out.append(np.sqrt(np.maximum(0, cv.GaussianBlur(gray**2, (0, 0), r) - b**2)))
    return cv.resize(
        cv.blur(np.dstack(out), (9, 9)), shape[::-1], interpolation=cv.INTER_LINEAR
    )


def adjacent(labels):
    pairs = []
    for i in range(1, labels.max() + 1):
        for j in range(i + 1, labels.max() + 1):
            if (
                (
                    cv.dilate((labels == i).astype("uint8"), np.ones((3, 3), "uint8"))[
                        labels == j
                    ]
                ).sum()
                > 5
            ):
                pairs.append((i, j))
    return pairs


def core(labels, j):
    d = cv.distanceTransform((labels == j).astype("uint8"), cv.DIST_L2, 5)
    return d > d.max() * 0.4


@torch.random.fork_rng(devices=[])
def train_texture(x, labels, pair, seed):
    torch.manual_seed(seed)
    pts = torch.tensor(
        np.stack(
            [
                np.argwhere(core(labels, j))[
                    np.random.default_rng(seed).choice(core(labels, j).sum(), 256)
                ]
                for j in pair
            ]
        )
    )
    z = torch.tensor(x)
    u = z[:, pts[:, :, 0], pts[:, :, 1]]
    mu = u.mean((0, 1, 2))
    sd = u.std((0, 1, 2)).clamp_min(0.001)
    net = nn.Sequential(
        nn.Linear(z.shape[-1], 32),
        nn.SiLU(),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(350):
        y = torch.randint(2, (512,))
        f = u[torch.randint(len(z), (512,)), y, torch.randint(256, (512,))]
        loss = nn.functional.binary_cross_entropy_with_logits(
            net((f - mu) / sd).flatten(), y.float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def pred(f):
        return np.stack(
            [
                net((torch.tensor(im) - mu) / sd).squeeze(-1).sigmoid().numpy()
                for im in f
            ]
        )

    return pred


def positions(labels, pair):
    masks = [core(labels, j) for j in pair]
    centers = np.array([np.argwhere(m).mean(0) for m in masks])
    result = []
    for i, m in enumerate(masks):
        d = np.argwhere(m) @ (centers[1 - i] - centers[i])
        result.append((m, (d - d.min()) / np.ptp(d)))
    return result


def summary(z, x):
    return np.stack(
        [
            z.mean(1),
            z[:, x < 0.5].mean(1),
            z[:, x >= 0.5].mean(1),
            (z > 0.95).mean(1),
            (z < 0.05).mean(1),
            z.std(1),
        ],
        1,
    )


def simulate(q, pos, seed):
    rng = np.random.default_rng(seed)
    data = []
    targets = []
    for kind in range(6):
        for _ in range(2):
            n = len(q)
            p = rng.uniform(0.03, 0.9, (n, 1))
            role = rng.integers(2, size=(n, 1))
            stats = []
            for i, (m, x) in enumerate(pos):
                z = q[:, m] if i == 0 else 1 - q[:, m]
                other = pos[1 - i][0]
                source = q[:, other] if i == 0 else 1 - q[:, other]
                y = source[
                    np.arange(n)[:, None], rng.integers(source.shape[1], size=z.shape)
                ]
                if kind == 1:
                    # contiguous movement of the interface, including complete replacement
                    z = np.where(
                        (role == i) & (x > rng.uniform(-0.3, 0.85, (n, 1))), y, z
                    )
                elif kind == 2:
                    # broad mixing of patches across the two regions
                    rate = (p if i == 0 else 1 - p) + rng.normal(0, 0.12, (n, 1))
                    z = np.where(rng.random(z.shape) < np.clip(rate, 0.05, 0.96), y, z)
                elif kind == 5 and i == 1:
                    z = np.where(
                        rng.random(z.shape) < rng.uniform(0.35, 0.96, (n, 1)), y, z
                    )
                elif kind == 3 and i == 0:
                    # partial changes in texture at the same location
                    w = np.clip(p + rng.normal(0, 0.32, z.shape), 0, 1)
                    z = z * (1 - w) + y * w
                elif kind == 4:
                    z = np.where(
                        (role == i)
                        & (rng.random(z.shape) < rng.uniform(0, 0.15, (n, 1))),
                        y,
                        z,
                    )
                stats.append(summary(z, x))
            data.append(np.column_stack(stats))
            targets.extend([(0, 0, 2, 1, 0, 2)[kind]] * n)
    return np.vstack(data), np.array(targets)


@torch.random.fork_rng(devices=[])
def train_extent(q, pos, seed):
    torch.manual_seed(seed)
    x, y = simulate(q, pos, seed)
    mu = x.mean(0)
    sd = x.std(0).clip(0.01)
    z = torch.tensor((x - mu) / sd, dtype=torch.float32)
    y = torch.tensor(y)
    net = nn.Sequential(nn.Linear(z.shape[1], 32), nn.SiLU(), nn.Linear(32, 3))
    opt = torch.optim.AdamW(net.parameters(), lr=0.008)
    for _ in range(450):
        ids = torch.randint(len(y), (128,))
        loss = nn.functional.cross_entropy(
            net(z[ids] + torch.randn_like(z[ids]) * 0.08), y[ids]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def pred(q):
        t = np.column_stack(
            [
                summary(q[:, m] if i == 0 else 1 - q[:, m], x)
                for i, (m, x) in enumerate(pos)
            ]
        )
        return net(torch.tensor((t - mu) / sd, dtype=torch.float32)).softmax(1).numpy()

    return pred


def fit_normal(x, validation, labels, seed):
    # Order the two roles by fine-scale contrast, regardless of spatial orientation.
    pair = sorted(adjacent(labels)[0], key=lambda j: x[:, core(labels, j), 5].mean())
    pos = positions(labels, pair)
    predict = train_texture(x, labels, pair, seed)
    q = predict(x)
    extent = train_extent(q, pos, seed)
    normal = np.vstack([extent(q), extent(predict(validation))])
    limits = np.maximum(0.2, normal[:, 1:].max(0) * 2)
    if np.any(limits >= 1):
        return None
    single = np.uint8(labels == pair[0])
    whole = np.uint8(np.isin(labels, pair))
    interior = cv.erode(whole, cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3)))
    return pair, predict, extent, limits, single, whole, interior


def collect(root, seed, train=None, images=None):
    def paths(g):
        folder = root / {"train": "train/good", "val": "validation/good"}.get(
            g, "test/" + g
        )
        return sorted(folder.glob("*.png"))

    if train is None:
        train = np.stack([thumbnail(read(p)) for p in paths("train")])
    labels = regions.discover(np.stack([regions.features(im) for im in train]))
    if labels is None or len(adjacent(labels)) != 1:
        return None

    def load(g):
        if images is not None:
            return images[g]

        def features(p):
            im = read(p)
            scale = 320 / max(im.shape[:2])
            return texture(
                cv.resize(im, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA),
                labels.shape,
            )

        return np.stack([features(p) for p in paths(g)])

    fitted = fit_normal(load("train"), load("val"), labels, seed)
    if fitted is None:
        return None
    pair, predict, extent, limits, single, whole, interior = fitted
    records = {}
    for g in GROUPS:
        probs = extent(predict(load(g)))
        for path, p in zip(paths(g), probs, strict=True):
            j = int(p[1:].argmax())
            if p[j + 1] <= limits[j]:
                continue
            shape = read(path).shape[:2]
            truth = (
                np.zeros(shape, bool)
                if g == "good"
                else load_mask(root, g, path, shape)
            )
            masks = (whole, interior) if j else (single, single)
            records[g + "/" + path.stem] = [
                int(truth.sum()),
                p.tolist(),
                [
                    count(
                        cv.resize(m, shape[::-1], interpolation=cv.INTER_NEAREST) > 0,
                        truth,
                    )[1:]
                    for m in masks
                ],
            ]
    return {
        "roles": pair,
        "areas": [int(single.sum()), int(whole.sum())],
        "limits": limits.tolist(),
        "images": records,
    }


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
