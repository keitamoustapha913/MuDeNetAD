"""Learn repeated elongated material from isolated normal examples."""

import argparse
import itertools
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.fft import rfft2
from torch import nn

from localization_metrics import load_mask

from . import mobile_counts as mobile
from .data import read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS
from .site_enclosure import bounds, enclosure, frame


def elongated(im, level, radius):
    contours = cv.findContours(
        np.uint8(im > level), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
    )[0]
    for c in contours:
        (x, y), (w, h), a = cv.minAreaRect(c)
        if h > w:
            w, h, a = h, w, a + 90
        if (
            w > 5 * radius
            and w > 2 * h
            and 1.5 * radius < h < 3.4 * radius
            and cv.contourArea(c) > 0.35 * w * h
        ):
            yield x, y, w, h, a


def discover(train, spec):
    _, sign, threshold, radius, *_ = spec
    best = None
    for level in range(threshold + 10, min(241, threshold + 81), 10):
        rows = [
            list(elongated(im if sign == 1 else 255 - im, level, radius))
            for im in train
        ]
        sizes = [round(r[2]) for group in rows for r in group]
        if not sizes:
            continue
        hist = np.bincount(sizes)
        first = int(hist.argmax())
        hist[np.abs(np.arange(len(hist)) - first) < 2 * radius] = 0
        if not hist.max():
            continue
        modes = sorted([first, int(hist.argmax())])
        pairs = {}
        for i, group in enumerate(rows):
            matches = [
                [r for r in group if abs(r[2] - mode) < radius / 2] for mode in modes
            ]
            if all(len(m) == 1 for m in matches):
                pairs[i] = [m[0] for m in matches]
        if best is None or len(pairs) > len(best[2]):
            best = level, modes, pairs
    if best and len(best[2]) >= max(12, 0.15 * len(train)):
        return best
    return None


def target(rows, shape, radius):
    m = np.zeros(shape, "B")
    for x, y, w, h, a in rows:
        corners = cv.boxPoints(((x, y), (w, 1.67 * radius), a))
        cv.fillConvexPoly(m, np.int32(corners), 1)
    return m[8 : shape[0] - 7 : 5, 8 : shape[1] - 7 : 5]


def texture(im):
    x = np.lib.stride_tricks.sliding_window_view(im, (32, 32))[::10, ::10]
    win = np.hanning(32).astype("f")
    a = np.abs(rfft2(x * win[:, None] * win))
    yy, xx = np.meshgrid(np.fft.fftfreq(32) * 32, np.arange(17), indexing="ij")
    r = np.hypot(xx, yy)
    bins = [2, 5, 6.5, 8, 10, 13, 15.5]
    signals = [x.mean((-2, -1)), x.std((-2, -1))]
    for lo, hi in itertools.pairwise(bins):
        z = a[:, :, (r >= lo) & (r < hi)]
        signals.extend([z.max(-1), z.mean(-1)])
    return np.stack(signals, -1).astype("f")


@torch.random.fork_rng(devices=[])
def fit(features, labels, seed):
    torch.manual_seed(seed)
    x = torch.tensor(features)
    y = torch.tensor(labels)
    mean = x.mean((0, 1, 2))
    sd = x.std((0, 1, 2)).clamp_min(0.01)
    net = nn.Sequential(
        nn.Linear(x.shape[-1], 32),
        nn.SiLU(),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    samples = [((x - mean) / sd)[y == j] for j in [0, 1]]
    for _ in range(500):
        v = torch.cat([a[torch.randint(len(a), (512,))] for a in samples])
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(v).flatten(), torch.arange(2, dtype=torch.float).repeat_interleave(512)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def pred(a):
        return net((torch.tensor(a) - mean) / sd).squeeze(-1).numpy()

    return pred


def evidence(field, length, radius):
    active = np.uint8(field > 2)
    nearby = cv.boxFilter(active, -1, (3, 3), normalize=False)
    pts = np.argwhere((active > 0) & (nearby >= 4))
    if not len(pts):
        return [0, 0]
    angles = np.arange(0, np.pi, np.pi / 36)
    across = pts @ np.stack([np.cos(angles), np.sin(angles)])
    along = pts @ np.stack([-np.sin(angles), np.cos(angles)])
    best = 0
    for start in range(0, len(pts), 64):
        near = np.abs(across[:, None] - across[None, start : start + 64]) <= radius / 3
        near &= np.abs(along[:, None] - along[None, start : start + 64]) <= np.ceil(
            length / 10
        )
        best = max(best, int(near.sum(0).max()))
    return [len(pts), len(pts) - best]


def geometry(im):
    return frame(cv.cvtColor(im, cv.COLOR_GRAY2BGR))


def margins(train, raw, spec, *, radius_scale=4):
    k = spec[4]
    frames = []
    centers = []
    for im, full in zip(train, raw, strict=True):
        points = mobile.candidates(im, spec)
        if len(points) != k:
            continue
        box = geometry(full)
        if box is not None:
            frames.append(box)
            centers.append(points * 2)
    if not frames:
        return None
    return bounds(frames, centers, radius_scale * spec[3])


def collect(root, seeds, cache=None):
    def paths(g):
        folder = root / {"train": "train/good", "val": "validation/good"}.get(
            g, "test/" + g
        )
        return sorted(folder.glob("*.png"))

    def load(g):
        if cache is not None:
            return cache[g]
        return np.stack([cv.cvtColor(read(p), cv.COLOR_BGR2GRAY) for p in paths(g)])

    train = (
        cache["gray"]
        if cache is not None
        else np.stack([mobile.gray(p) for p in paths("train")[:64]])
    )
    spec = mobile.discover(train[:64])
    if spec[0] < 0.6:
        return dict.fromkeys(seeds)
    if cache is None:
        train = np.stack([mobile.gray(p) for p in paths("train")])
    found = discover(train, spec)
    if found is None:
        return dict.fromkeys(seeds)
    level, modes, pairs = found
    raw = load("train")
    margin = margins(train, raw, spec)
    if margin is None:
        return dict.fromkeys(seeds)
    x = np.stack([texture(raw[i]) for i in pairs])
    y = np.stack([target(rows, train.shape[1:], spec[3]) for rows in pairs.values()])
    nets = {s: fit(x, y, s) for s in seeds}

    def scores(net, features):
        return np.array([evidence(f, modes[-1], spec[3]) for f in net(features)])

    val = np.stack([texture(im) for im in load("val")])
    result = {}
    for s, net in nets.items():
        low = scores(net, val).min(0)
        result[s] = {
            "level": level,
            "lengths": modes,
            "examples": len(pairs),
            "margins": margin.tolist(),
            "minimum": low.tolist(),
            "images": {},
        }
    for group in GROUPS:
        batch = load(group)
        features = np.stack([texture(im) for im in batch])
        values = {s: scores(net, features) for s, net in nets.items()}
        for i, (path, im) in enumerate(zip(paths(group), batch, strict=True)):
            box = geometry(im)
            if box is None:
                continue
            mask = enclosure(im.shape, box, margin)
            if mask is None:
                continue
            truth = (
                np.zeros_like(mask)
                if group == "good"
                else load_mask(root, group, path, im.shape)
            )
            counts = count(mask, truth)
            for s in seeds:
                result[s]["images"][group + "/" + path.stem] = [
                    values[s][i].tolist(),
                    counts,
                ]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seeds = (42, 7)
    data = {s: {} for s in seeds}
    for root in args.roots:
        for seed, record in collect(root, seeds).items():
            data[seed][root.name] = record
    print(json.dumps(data, allow_nan=False, separators=(",", ":")))
