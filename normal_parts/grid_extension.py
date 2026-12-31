"""Learn to detect shortened and curved extensions from normal grid cells."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .grid_fragment import extract, grid_loader, normal_grid
from .grid_instances import GROUPS, count, read, sections


def geometry(model):
    body, tip, data = model
    if not tip.any():
        return None
    start = np.where(body)[1].max()
    length = int(np.where(tip)[1].max() - start)
    if length < 10:
        return None
    center = int(np.median(np.where(tip)[0]))
    views = [d for d in data if not d[0]]
    return int(start), center, length, np.stack([d[3].ravel() for d in views]), views


def samples(ims, xy, geo):
    start, center, length, vectors, views = geo
    rows = []
    crops = []
    radius = round(length * 0.75)
    width = length + 5
    for i, im in enumerate(ims):
        for cell in sections(im, xy)[0]:
            row = extract(im, cell)
            if row is None:
                continue
            p, z, _, _ = row
            raw = vectors @ z
            k = raw.argmax()
            if raw[k] < 0.89:
                continue
            M = views[k][-1].copy()
            M[:, 2] += p - 24
            # Keep both ends and the area beyond a cell wall to detect reversed poses.
            patch = cv.warpAffine(
                im,
                M,
                (start + width, center + radius + 1),
                flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                borderValue=(30, 30, 30),
            )[center - radius :]
            crops.append([patch[:, start:], patch[:, :width][:, ::-1]])
            M[:, 2] += M[:, :2] @ [start, center - radius]
            rows.append((i, float(raw[k]), M))
    return np.asarray(crops), rows


def features(p):
    b, _, r = p.astype("f").transpose(3, 0, 1, 2)
    return np.stack([((r - 35) / 55).clip(0, 1), ((r - b) / 32).clip(0, 1)], 1)


def train_detector(p, seed):
    torch.manual_seed(seed)
    nn = torch.nn
    x = torch.from_numpy(features(p))
    n, c, h, w = x.shape
    net = nn.Sequential(
        nn.Flatten(), nn.Linear(c * h * w, 64), nn.ReLU(), nn.Linear(64, 3)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    for _ in range(500):
        a = x[torch.randint(n, (128,))]
        cut = torch.rand(128, 1, 1) * (w // 2) + 1
        bend = (torch.rand(128, 1, 1) * 0.8 + 0.35) * torch.sign(torch.randn(128, 1, 1))
        dy = (xx - cut).clamp(min=0) * bend
        grid = torch.stack(
            [2 * xx.expand_as(dy) / (w - 1) - 1, 2 * (yy - dy) / (h - 1) - 1], -1
        )
        bent = nn.functional.grid_sample(a, grid, align_corners=True)
        cutout = a * ((xx < cut) | (abs(yy - h // 2) > h // 6))[:, None]
        v = torch.cat([a, cutout[:64], bent[64:]])
        target = torch.arange(4).repeat_interleave(64).sub(1).clamp(min=0)
        loss = nn.functional.cross_entropy(net(v), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def strength(p):
    b, _, r = p.astype("f").transpose(3, 0, 1, 2)
    z = np.minimum((r - 35) / 38, (r - b) / 16).clip(0, 1)
    a = np.arange(2, p.shape[2] - 5)
    y = p.shape[1] // 2 + np.arange(-3, 4)[:, None] * a / a[-1]
    vals = np.stack([z[:, np.rint(y).astype(int) + j, a] for j in [-1, 0, 1]], 0).max(0)
    return vals.mean(-1).max(1)


def score_batch(batch, net):
    crops, rows = batch
    if not rows:
        return {}
    with torch.no_grad():
        logits = net(torch.from_numpy(features(crops[:, 0]))).numpy()
    margin = logits[:, 1:].max(1) - logits[:, 0]
    forward = strength(crops[:, 0])
    reverse = strength(crops[:, 1])
    best = {}
    for k, (i, fit, M) in enumerate(rows):
        if fit <= 0.90 or (fit <= 0.97 and reverse[k] >= 0.9) or forward[k] >= 0.87:
            continue
        score = round(float(margin[k] + 20 * (0.87 - forward[k])), 4)
        if i not in best or score > best[i][0]:
            best[i] = (score, crops[k, 0], M)
    return best


def masks_for(P, M, shape):
    b, _, r = P.astype("f").transpose(2, 0, 1)
    y, x = np.indices(r.shape)
    y = y - r.shape[0] // 2
    length = r.shape[1] - 5
    fg = (
        (r - b > 13)
        & (r > 49)
        & (abs(y) <= x * 0.8 + 2)
        & (x >= 1)
        & (x * x + y * y <= (length + 1) ** 2)
    )
    _, L = cv.connectedComponents(fg.astype("B"))
    connected = np.isin(L, np.unique(L[(x < 4) & (abs(y) <= 2) & fg])) & fg
    straight = (x >= 1) & (x <= length) & (abs(y) <= 1)
    close = connected & (abs(y) <= 2)
    end = np.where(close)[1].max(initial=0)
    short = straight & (x >= end)
    # A long run off the axis is a bend.
    bent = (connected & (abs(y) >= 3)).sum() >= 4
    union = straight | connected
    if connected.sum() > 3.4 * length:
        union = straight
    choice = union if bent else short

    return [
        cv.warpAffine(m.astype("f"), 2 * M, shape[::-1]) > 0.4
        for m in (straight, union, choice)
    ]


def fit_extension(normal, val, xy, model, seed):
    geo = geometry(model)
    if geo is None:
        return None
    batch = samples(normal, xy, geo)
    if not batch[1]:
        return None
    net = train_detector(batch[0][:, 0], seed)
    limit = max(
        [5.0]
        + [
            v[0]
            for group in (batch, samples(val, xy, geo))
            for v in score_batch(group, net).values()
        ]
    )
    return geo, net, limit, len(batch[1])


def collect(root, seed, train=None, images=None):
    loader = grid_loader(root, train, images)
    if loader is None:
        return None
    paths, load = loader
    normal = load("train")
    grid = normal_grid(normal)
    if grid is None:
        return None
    xy, _, model = grid
    fitted = fit_extension(normal, load("val"), xy, model, seed)
    if fitted is None:
        return None
    geo, net, limit, examples = fitted
    records = {}
    for g in GROUPS:
        files = paths(g)
        ims = load(g)
        for i, (peak, P, M) in score_batch(samples(ims, xy, geo), net).items():
            if peak <= limit:
                continue
            path = files[i]
            opts = masks_for(P, M, tuple(2 * d for d in ims[i].shape[:2]))
            shape = read(path).shape[:2]
            truth = (
                np.zeros(shape, bool)
                if g == "good"
                else load_mask(root, g, path, shape)
            )
            masks = [
                cv.resize(m.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST)
                > 0
                for m in opts
            ]
            records[g + "/" + path.stem] = [
                peak,
                int(truth.sum()),
                [count(m, truth)[1:] for m in masks],
            ]
    return {"limit": limit, "examples": examples, "images": records}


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
