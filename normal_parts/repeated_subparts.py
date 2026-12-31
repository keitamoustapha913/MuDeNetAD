"""Infer the pitch of repeated subparts and learn local color changes."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .logical_scan_check import count
from .paired_instances import rectangles
from .paired_links import GROUPS, orientation, read, thumbnail

METHODS = ("row", "localized")


def align(im, box, j):
    (x, y), (w, h), t = box
    if abs(t) > 45:
        t += 90
        w, h = h, w
    a = np.deg2rad(t)
    u = np.array([np.cos(a), np.sin(a)]) * (1 - 2 * j)
    v = np.array([-np.sin(a), np.cos(a)])
    o = np.array([x, y])
    yy, xx = np.indices((100, 64)) - np.array([50, 32])[:, None, None]
    view = cv.remap(
        im,
        (o + xx[:, :, None] * u + yy[:, :, None] * v).astype("f"),
        None,
        cv.INTER_LINEAR,
    )
    return np.ptp(view, axis=2).astype("f"), h, o, u, v


def layout(views):
    colors = np.stack([r[0] for r in views])
    heights = np.array([r[1] for r in views])
    tall = colors[heights > np.percentile(heights, 75), 18:82]
    if len(tall) < 4:
        return None
    edge = np.diff(tall, axis=1)
    corr = np.array([(edge[:, i:] * edge[:, :-i]).mean() for i in range(1, 33)])
    peaks = [
        k + 1
        for k in range(1, len(corr) - 1)
        if corr[k] >= corr.max() * 0.5 and corr[k] > max(corr[k - 1], corr[k + 1])
    ]
    if not peaks:
        return None
    pitch = float(peaks[0])
    if len(peaks) > 1 and abs(peaks[1] - 2 * pitch) <= 2:
        pitch = peaks[1] / 2
    profile = colors[:, 44:56].mean((0, 1))
    active = np.flatnonzero(profile > 0.2 * profile.max())
    core = np.flatnonzero(profile > 0.9 * profile.max())
    if len(core) < 3 or len(active) < 9 or not 5 <= pitch <= 30:
        return None
    lo, hi = int(active.min()) - 1, int(active.max()) + 1
    if lo < 0:
        return None
    height = (colors[:, :, core].mean(2) > profile.max() / 2).sum(1)
    offset = float(np.median(heights - height))
    return [pitch, offset, lo, hi]


def profiles(view, params):
    s, h, *_ = view
    pitch, offset, lo, hi = params
    n = round((h - offset) / pitch)
    if not 2 <= n <= 6:
        return None
    centers = (np.arange(n) - (n - 1) / 2) * pitch
    margin = round(pitch / 3)
    if centers[-1] + margin >= 49:
        return None
    return np.stack(
        [
            s[round(50 + t) - margin : round(50 + t) + margin + 1, lo:hi].mean(0)
            for t in centers
        ]
    )


@torch.random.fork_rng(devices=[])
def fit(rows, seed):
    x = torch.tensor(np.concatenate(rows), dtype=torch.float32) / 255
    torch.manual_seed(seed)
    nn = torch.nn
    net = nn.Sequential(nn.Linear(x.shape[1], 32), nn.ReLU(), nn.Linear(32, 3))
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    for _ in range(160):
        b = x[torch.randint(len(x), (128,))]
        rev = b.flip(1)
        dim = torch.arange(x.shape[1]) >= torch.randint(
            x.shape[1] // 4, x.shape[1] // 2, (128, 1)
        )
        rev[dim] = torch.rand_like(b)[dim] * 0.3
        tip = b.clone()
        erased = torch.arange(x.shape[1]) >= torch.randint(
            x.shape[1] // 2, 2 * x.shape[1] // 3, (128, 1)
        )
        tip[erased] = torch.rand_like(b)[erased] * 0.3
        z = torch.cat([b, rev, tip])
        loss = nn.functional.cross_entropy(
            net(z + 0.06 * torch.randn_like(z)),
            torch.arange(3).repeat_interleave(len(b)),
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def region(view, params, idx, n, tip):
    _, _, o, u, v = view
    pitch, _, lo, hi = params
    if tip:
        lo = hi - round(pitch)
    c = o + v * ((idx - (n - 1) / 2) * pitch)
    corners = np.array(
        [
            c + u * x + v * y
            for x, y in [
                (lo - 32, -pitch / 2),
                (hi - 33, -pitch / 2),
                (hi - 33, pitch / 2),
                (lo - 32, pitch / 2),
            ]
        ]
    )
    mask = np.zeros((320, 640), "B")
    cv.fillConvexPoly(mask, np.rint(2 * corners + 0.5).astype("i"), 1)
    return mask


@torch.no_grad()
def infer(net, views, params, limit):
    opts = []
    for view in views:
        z = profiles(view, params)
        if z is None:
            continue
        p = net(torch.tensor(z, dtype=torch.float32) / 255).softmax(1).numpy()
        idx = int(p[:, 0].argmin())
        normal = np.delete(z, idx, axis=0)
        if (
            p[idx, 0] >= 0.5
            or np.sum(p[:, 0] < 0.5) != 1
            or normal[:, normal.shape[1] // 2 :].mean(1).min() < limit
        ):
            continue
        opts.append(
            (
                float(p[idx, 2]),
                [region(view, params, idx, len(z), tip) for tip in (False, True)],
            )
        )
    return opts[0] if len(opts) == 1 else None


def fit_normal(normals, validation, seed):
    cut = float(np.percentile(normals.max(-1), 40))

    def parts(im):
        boxes = rectangles(im, cut)
        return [align(im, b, j) for j, b in enumerate(boxes)] if len(boxes) == 2 else []

    train_views = [v for im in normals for v in parts(im)]
    if not train_views:
        return None
    params = layout(train_views)
    if params is None:
        return None

    def rows(views):
        return [z for v in views if (z := profiles(v, params)) is not None]

    training = rows(train_views)
    if not training:
        return None
    net = fit(training, seed)
    valid = rows([v for im in validation for v in parts(im)])
    limit = 0.9 * float(
        min(z[:, z.shape[1] // 2 :].mean(1).min() for z in training + valid)
    )
    return net, parts, params, limit


def collect(root, seed, train=None, images=None):
    def paths(g):
        folder = root / {"train": "train/good", "val": "validation/good"}.get(
            g, "test/" + g
        )
        return sorted(folder.glob("*.png"))

    if train is None:
        train = np.stack([thumbnail(read(p)) for p in paths("train")])
    found = orientation(train)
    if found is None:
        return None
    turn, rate = found

    def load(g):
        if images is not None:
            return images[g]
        return np.stack(
            [
                cv.resize(
                    np.rot90(read(path), turn), (320, 160), interpolation=cv.INTER_AREA
                )
                for path in paths(g)
            ]
        )

    learned = fit_normal(load("train"), load("val"), seed)
    if learned is None:
        return None
    net, parts, params, limit = learned
    records = {}
    for g in GROUPS:
        for path, im in zip(paths(g), load(g), strict=True):
            result = infer(net, parts(im), params, limit)
            if result is None:
                continue
            score, opts = result
            shape = read(path).shape[:2]
            truth = (
                np.zeros(shape, bool)
                if g == "good"
                else load_mask(root, g, path, shape)
            )
            masks = [
                cv.resize(
                    np.rot90(m, -turn), shape[::-1], interpolation=cv.INTER_NEAREST
                )
                > 0
                for m in opts
            ]
            records[g + "/" + path.stem] = [
                score,
                int(truth.sum()),
                [count(m, truth)[1:] for m in masks],
            ]
    return {
        "rate": rate,
        "turn": turn,
        "layout": params,
        "limit": limit,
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
