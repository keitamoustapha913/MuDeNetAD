"""Learn local tip appearance from the two normal lengths in healthy pairs."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_dense_pair_rank_report import evaluate
from .shared_dense_spans import paint


def strips(images, rows, angles, radius, longest):
    pad = round(0.85 * radius)
    y, x = np.meshgrid(
        np.linspace(-radius, radius, 29),
        np.arange(-pad, longest + round(0.75 * radius) + 1),
        indexing="ij",
    )
    theta = np.deg2rad(angles)[:, :, None, None]
    u = np.stack(
        [x * np.cos(theta) - y * np.sin(theta), x * np.sin(theta) + y * np.cos(theta)],
        -1,
    )
    coords = u + rows[:, :2, None, None, 3:5]
    return np.stack(
        [
            cv.remap(
                im, grid.reshape(-1, x.shape[1], 2).astype("f"), None, cv.INTER_LINEAR
            ).reshape(grid.shape[:-1])
            for im, grid in zip(images, coords, strict=True)
        ]
    )


def tensor(fields):
    return (
        torch.tensor(fields.reshape(-1, *fields.shape[-2:])).float()[:, None] / 128 - 1
    )


@torch.random.fork_rng(devices=[])
def train(fields, sizes, radius, seed, steps=220):
    torch.manual_seed(seed)
    x = tensor(fields)
    net = nn.Sequential(
        nn.Conv2d(1, 8, (5, 5), stride=(2, 1)),
        nn.SiLU(),
        nn.Conv2d(8, 12, (5, 5), stride=(2, 1)),
        nn.SiLU(),
        nn.Conv2d(12, 12, (5, 7)),
        nn.SiLU(),
        nn.Conv2d(12, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    # The sliding window spans 15 pixels. Measure its center from the head.
    pad = round(0.85 * radius)
    d = torch.arange(x.shape[-1] - 14) + 7 - pad
    tips = torch.tensor(sizes) - radius // 2
    allowed = (d[:, None] - tips).abs().amin(1) < max(2, round(radius / 4))
    middle = int(tips.float().mean()) + pad + 2
    brightness = x[:, :, 10:19, middle - radius // 2 : middle + radius // 2].mean(
        (1, 2, 3)
    )
    longer = brightness.view(-1, 2).argsort(1).flatten()
    anchors = tips[longer] + pad - 7
    for j in range(steps):
        ids = torch.randint(len(x), (32,))
        y = x[ids]
        if j % 2:
            y = y.flip(2)
        scores = net(y).flatten(1)
        # After warmup, let the network move each label within a normal tip band.
        idx = (
            scores.detach().masked_fill(~allowed, -torch.inf).argmax(1)
            if j > 50
            else anchors[ids]
        )
        t = ((torch.arange(len(d)) - idx[:, None]).abs() <= 2).float()
        loss = nn.functional.binary_cross_entropy_with_logits(
            scores, t, pos_weight=torch.tensor(5.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.requires_grad_(False), d.numpy()


def predict(model, fields):
    x = tensor(fields)
    return (
        torch.cat([model(y) for y in x.split(32)]).reshape(len(fields), 2, -1).numpy()
    )


def review(rows, angles, lengths, early, margin, held, sizes, radius, prior):
    supported = early & (rows[:, :2, 1] > 0) & (rows[:, 1, 0, None] > 0)
    confirmed = supported & (margin > margin[:held].max())
    for name in ["prefix", "strict", "single", "pair", "companion"]:
        out = list(prior)
        for j, old in enumerate(prior):
            i = j + held
            active = supported[i] if name == "prefix" else confirmed[i]
            if not active.any() or not np.isfinite(rows[i]).all():
                continue
            if (
                name != "prefix"
                and (name == "strict" or old.any())
                and margin[i, active].max() <= 0
            ):
                continue
            mask = np.zeros_like(old)
            for k in np.flatnonzero(
                early[i] if name in ("pair", "companion") else active
            ):
                row = rows[i, k].copy()
                row[5] = angles[i, k]
                offset = lengths[i, 1 - k] + radius // 2 - sizes.mean()
                short = offset < 0
                # In the middle half of the gap, ask the appearance classifier.
                if name == "companion" and abs(offset) < (sizes[1] - sizes[0]) / 4:
                    short = rows[i, 1 - k, 2] > 0
                target = sizes[int(short)]
                mask |= paint(
                    mask.shape,
                    row,
                    lengths[i, k] + radius // 2,
                    target,
                    round(0.85 * radius),
                )
            out[j] = mask
        yield name, out


def compare(images, profiles, angles, rows, d, sizes, radius, nt, held, prior, seed):
    first = strips(images, rows, angles, radius, sizes[-1])
    second = strips(images, rows, rows[:, :2, 5], radius, sizes[-1])
    net, dist = train(first[:nt], sizes, radius, seed)
    scores = np.maximum(predict(net, first), predict(net, second))
    stop = sizes[0] - radius // 2 - np.diff(sizes)[0] / 3
    window = (dist >= sizes[0] - radius // 2 - np.diff(sizes)[0]) & (dist < stop)
    margin = scores[:, :, window].max(-1) - scores[:, :, dist >= stop].max(-1)
    lengths = d[(profiles - 0.5).cumsum(-1).argmax(-1)]
    early = (lengths >= 1.5 * radius) & (lengths < stop)
    yield from review(rows, angles, lengths, early, margin, held, sizes, radius, prior)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    args = sys.argv[2:]
    archives = [
        (int(seed), path) for seed, path in zip(args[::2], args[1::2], strict=True)
    ]
    for line in evaluate(Path(sys.argv[1]), archives, extension=compare):
        print(line, flush=True)
