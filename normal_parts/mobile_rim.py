"""Identify a familiar rim even if its center or a short arc is damaged."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .logical_scan_check import count
from .mobile_balance import band, features, radial_samples, ring
from .mobile_counts import GROUPS, gray


def outer_features(x):
    return features(x[:, :, 12:, :])


@torch.random.fork_rng(devices=[])
def fit_rim(data, k, seed):
    torch.manual_seed(seed)
    x = torch.tensor(outer_features(data))
    nn = torch.nn
    net = nn.Sequential(
        nn.Linear(x.shape[-1], 32),
        nn.SiLU(),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.006)
    for _ in range(160):
        rows = x[torch.randint(len(x), (64,))]
        score = net(rows).squeeze(-1)
        loss = (
            nn.functional.softplus(-score[:, :k]).mean()
            + nn.functional.softplus(score[:, k:]).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def rim_scores(net, x):
    with torch.no_grad():
        return net(torch.tensor(outer_features(x))).squeeze(-1).numpy()


@torch.random.fork_rng(devices=[])
def fit_gaps(data, seed):
    torch.manual_seed(seed)
    x = torch.tensor(data.reshape(-1, 27, 96) / 128 - 1)
    nn = torch.nn
    net = nn.Sequential(
        nn.Conv1d(27, 24, 3, padding=1, padding_mode="circular"),
        nn.SiLU(),
        nn.Conv1d(24, 16, 5, padding=2, padding_mode="circular"),
        nn.SiLU(),
        nn.Conv1d(16, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(220):
        b = x[torch.randint(len(x), (48,))].clone()
        mask = (
            torch.arange(96)[None] - torch.randint(96, (48, 1))
        ) % 96 < torch.randint(3, 35, (48, 1))
        mask[:16] = False
        delta = torch.arange(27)[None, :, None] - torch.randint(8, 15, (48, 1, 1))
        alpha = mask[:, None] * (delta >= 0) * (0.6 + 0.4 * torch.rand(48, 1, 1))
        base = b[:, :7].mean((1, 2), keepdim=True) + 0.04 * torch.randn_like(b)
        score = net(b + alpha * (base - b))[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(score, mask.float())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


@torch.no_grad()
def gap_scores(net, data):
    return (
        net(torch.tensor(data.reshape(-1, 27, 96) / 128 - 1))[:, 0]
        .reshape(*data.shape[:2], 96)
        .numpy()
    )


def contrast(x):
    b = x[:, :, 13:24].max(2)
    c = np.median(x[:, :, 3:8], (2, 3))[:, :, None]
    return (b - c) / (np.median(b, 2, keepdims=True) - c).clip(10)


def measures(x):
    z = contrast(x)
    flat = (np.maximum(0.25 - z, 0) / (x[:, :, 13:24].std(2) + 2)).sum(2)
    both = np.minimum(np.roll(z, 5, axis=-1), np.roll(z, -5, axis=-1))
    drop = (np.maximum(0, 0.35 - z) * np.maximum(0, both - z)).max(2)
    return np.stack([x[:, :, 4:10].std((2, 3)), flat, drop], -1)


def supported(values, scores, k):
    # Spare peaks can recover a filled center. A weak spare can also be
    # background, where absence of a bright arc is uninformative.
    result = np.where(scores[..., None] > -1, values, 0)
    result[:, k:, 1:] = 0
    return result


def fit(train, val, k, seed):
    net = fit_rim(train, k, seed)
    gap = fit_gaps(train[:, :k], seed)
    limits = np.zeros(3)
    for x in (train, val):
        evidence = supported(measures(x), rim_scores(net, x), k)
        limits = np.maximum(limits, evidence.max((0, 1)))
    return net, gap, (limits * [1.1, 5, 1.15]).tolist()


def sector(shape, p, bounds, active):
    y, x = np.ogrid[: shape[0], : shape[1]]
    theta = np.arctan2(y - p[1], x - p[0])
    idx = np.rint(theta * len(active) / (2 * np.pi)).astype(int) % len(active)
    return ring(shape, p, bounds) & active[idx]


def propose(shape, p, x, gap, mode):
    if mode == 0:
        return [ring(shape, p, (0, r)) for r in (24, 12)]
    bounds = band(x.mean(1))
    if not bounds:
        return None
    ratio = contrast(x[None, None])[0, 0]
    return [sector(shape, p, bounds, a) for a in (ratio < 0.65, gap > 0)]


def collect(root):
    sampled = radial_samples(root)
    if sampled is None:
        return None
    k, scale, _, norm, full, sample, train, val = sampled
    fits = {s: fit(train, val, k, s) for s in (42, 7)}
    records = {s: {"limits": v[2], "images": {}} for s, v in fits.items()}
    for g in GROUPS:
        files = sorted((root / "test" / g).glob("*.png"))
        ims = [full(f) for f in files]
        pts, data = sample(map(gray, files), ims)
        values = measures(data)
        for s, (net, gap, limits) in fits.items():
            scores = rim_scores(net, data)
            angles = gap_scores(gap, data)
            valid = supported(values, scores, k)
            for i, path in enumerate(files):
                ratios = valid[i] / np.maximum(limits, 1e-6)
                # A filled center can itself suppress apparent rim contrast.
                modes = np.flatnonzero(ratios.max(0) > 1)
                if not len(modes):
                    continue
                mode = int(modes[0])
                j = ratios[:, mode].argmax()
                im = ims[i]
                masks = propose(
                    norm(im).shape, pts[i, j, :2] * 2, data[i, j], angles[i, j], mode
                )
                if masks is None:
                    continue
                truth = (
                    np.zeros_like(im, bool)
                    if g == "good"
                    else load_mask(root, g, path, im.shape)
                )
                pairs = []
                for m in masks:
                    if scale != 1:
                        m = (
                            cv.resize(
                                m.astype("B"),
                                im.shape[::-1],
                                interpolation=cv.INTER_NEAREST,
                            )
                            > 0
                        )
                    pairs.append(count(m, truth)[1:])
                records[s]["images"][g + "/" + path.stem] = [
                    mode,
                    float(ratios[j, mode]),
                    int(truth.sum()),
                    pairs,
                ]
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))
