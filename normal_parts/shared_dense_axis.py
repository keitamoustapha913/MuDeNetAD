"""Re-estimate directions inside visible material before projecting missing spans."""

import lzma
import sys
from functools import partial
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_dense_tip as tip
from .shared_dense_archive import write_masks
from .shared_dense_pair_rank_report import evaluate
from .shared_dense_spans import paint


@torch.random.fork_rng(devices=[])
def train(fields, seed, steps=300):
    """Rank the central cross section above its lateral translations."""
    torch.manual_seed(seed)
    x = (
        torch.tensor(fields.transpose(0, 1, 3, 2).copy()).float().reshape(-1, 29) / 128
        - 1
    )
    net = nn.Sequential(
        nn.Linear(17, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for j in range(steps):
        t = x[torch.randint(len(x), (128,))]
        if j % 2:
            t = t.flip(-1)
        y = net(t.unfold(-1, 17, 1)).squeeze(-1)
        loss = nn.functional.cross_entropy(y, torch.full((128,), 6))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.requires_grad_(False)


def refine(image, row, start, profile, shift=0):
    x, y, a, r = row[3:]
    if start < 1.5 * r:
        return row
    delta = np.arange(-16, 16.1, 0.5)
    theta = np.deg2rad(a + delta)[:, None, None]
    u = np.arange(round(0.65 * r), start - 1)
    v = (np.arange(-14 - shift, 15 + shift) * r / 14)[:, None]
    coords = np.stack(
        [
            x + u * np.cos(theta) - v * np.sin(theta),
            y + u * np.sin(theta) + v * np.cos(theta),
        ],
        -1,
    )
    z = (
        cv.remap(
            image, coords.reshape(-1, len(u), 2).astype("f"), None, cv.INTER_LINEAR
        )
        .reshape(coords.shape[:-1])
        .astype("f")
    )
    z = np.lib.stride_tricks.sliding_window_view(z, 29, axis=1)
    if isinstance(profile, nn.Module):
        sim = profile(torch.tensor(z[..., 6:-6].copy()) / 128 - 1).numpy()[..., 0]
    else:
        sim = ((z - z.mean(-1, keepdims=True)) @ (profile - profile.mean())) / (
            z.std(-1) + 10
        )
    values = sim.mean(-1)
    j, k = np.unravel_index(values.argmax(), values.shape)
    new = row.copy()
    new[5] += delta[j]
    new[3:5] += (
        (k - shift)
        * r
        / 14
        * np.array([-np.sin(theta[j, 0, 0]), np.cos(theta[j, 0, 0])])
    )
    return new


def draw(parts, ranges, shape, radius):
    return np.logical_or.reduce(
        [
            paint(
                shape,
                row,
                span[0] + radius // 2,
                span[1] + radius // 2,
                round(0.85 * radius),
            )
            for row, span in zip(parts, ranges, strict=True)
            if span is not None
        ]
    )


def candidates(row, ang, length, sizes, radius):
    """Recover only intervals drawn by the existing pair and endpoint checks."""
    short, long = sizes - radius // 2
    gap = long - short
    for angles in [ang, row[:2, 5]]:
        parts = row[:2].copy()
        parts[:, 5] = angles
        if parts[0, 2] * parts[1, 2] > 0:
            yield parts, [(short, long)] * 2
        early = (length >= 1.5 * radius) & (length < short - gap / 3)
        if early.any():
            ranges = []
            for j in range(2):
                offset = length[1 - j] - (short + long) / 2
                small = offset < 0 if abs(offset) >= gap / 4 else row[1 - j, 2] > 0
                ranges.append(
                    (length[j], long if small else short) if early[j] else None
                )
            yield parts, ranges


def blend(parts, neural, direct):
    average = (neural + direct) / 2
    return np.where((abs(neural[:, 5] - direct[:, 5]) < 6)[:, None], average, parts)


def review(images, angles, rows, lengths, sizes, radius, nt, held, prior, seed):
    strips = tip.strips(images[:nt], rows[:nt], angles[:nt], radius, sizes[-1])
    start = round(0.85 * radius) + radius + 1
    fields = strips[:, :, :, start : start + round(1.4 * radius)]
    profile = np.median(fields, (0, 1, 3))
    net = train(fields, seed)
    outputs = {k: list(prior) for k in ("direct", "neural", "average", "agreement")}
    for j, old in enumerate(prior):
        i = j + held
        if not old.any() or not np.isfinite(rows[i]).all():
            continue
        for parts, ranges in candidates(rows[i], angles[i], lengths[i], sizes, radius):
            if any(
                span is not None and row[0] <= 0
                for row, span in zip(parts, ranges, strict=True)
            ):
                continue
            if not np.array_equal(old, draw(parts, ranges, old.shape, radius)):
                continue
            a, b = parts.copy(), parts.copy()
            for k, span in enumerate(ranges):
                if span is not None:
                    a[k] = refine(images[i], parts[k], span[0], net)
                    b[k] = refine(images[i], parts[k], span[0], profile, 2)
            for name, updated in [
                ("direct", b),
                ("neural", a),
                ("average", (a + b) / 2),
                ("agreement", blend(parts, a, b)),
            ]:
                outputs[name][j] = draw(updated, ranges, old.shape, radius)
            break
    return outputs


def compare(images, profiles, angles, rows, d, sizes, radius, nt, held, prior, seed):
    baseline = dict(
        tip.compare(
            images, profiles, angles, rows, d, sizes, radius, nt, held, prior, seed
        )
    )["companion"]
    lengths = d[(profiles - 0.5).cumsum(-1).argmax(-1)]
    yield "prior", baseline
    yield from review(
        images, angles, rows, lengths, sizes, radius, nt, held, baseline, seed
    ).items()


def export(*args, root, save_to):
    seed = args[-1]
    for name, masks in compare(*args):
        if name == "agreement":
            with lzma.open(
                save_to / f"shared_dense_axis_{seed}.txt.xz", "xt"
            ) as stream:
                write_masks(root, seed, masks, stream)
        yield name, masks


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    args = sys.argv[2:]
    extension = compare
    if args[:1] == ["--save-to"]:
        extension = partial(export, root=Path(sys.argv[1]), save_to=Path(args[1]))
        args = args[2:]
    archives = [
        (int(seed), path) for seed, path in zip(args[::2], args[1::2], strict=True)
    ]
    for line in evaluate(Path(sys.argv[1]), archives, extension=extension):
        print(line, flush=True)
