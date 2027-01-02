"""Learn local continuity by removing and displacing pieces of healthy links."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_patch_relation as relation


def consensus(ids, v, count):
    """Reject isolated color matches far from the local center."""
    size = np.bincount(ids, minlength=count)
    if not len(ids):
        return np.zeros(0, bool)
    order = np.lexsort((v, ids))
    ranks = size.cumsum() - size
    a = v[order[ranks[ids] + (size[ids] - 1) // 2]]
    b = v[order[ranks[ids] + size[ids] // 2]]
    return np.abs(v - (a + b) / 2) <= 2 * max(1, np.median(size))


def profile(image, row, cut, robust=False):
    pair = relation.measure(image, row, cut)
    start = pair.depth[0] / 2
    length = pair.span - start - pair.depth[1] / 2
    first = round(start + 0.1 * length)
    count = round(0.8 * length)
    if count < 12:
        return None
    # Compare color after removing brightness, in the frame learned from the pair.
    color = pair.color - pair.color.mean()
    strength = image.astype("f") @ color.astype("f")
    index = np.rint(pair.u - first).astype(int)
    valid = (index >= 0) & (index < count)
    typical = (
        np.median(strength[valid & pair.colored]) if (valid & pair.colored).any() else 0
    )
    selected = valid & (strength > max(0, typical * 0.35))
    ids = index[selected]
    v = pair.v[selected]
    if robust:
        keep = consensus(ids, v, count)
        ids, v = ids[keep], v[keep]
    mass = np.bincount(ids, minlength=count)
    center = np.bincount(ids, weights=v, minlength=count) / mass.clip(1)
    spread = np.sqrt(
        np.bincount(ids, weights=(v - center[ids]) ** 2, minlength=count) / mass.clip(1)
    )
    return np.stack((mass, center, spread)), index, pair.v


def features(trace, width):
    mass, center, spread = trace
    ids = np.arange(len(mass))
    valid = mass > 0
    if valid.any():
        center = np.interp(ids, ids[valid], center[valid])
    else:
        center = np.zeros_like(center)
    values = [mass / width, spread / width]
    for step in (1, max(2, round(width))):
        left = (ids - step).clip(0)
        right = (ids + step).clip(max=len(ids) - 1)
        values.extend(
            [
                np.minimum(mass[left], mass[right]) / width,
                np.maximum(mass[left], mass[right]) / width,
                np.abs(center[left] - center[right]) / width,
                np.abs(center - (center[left] + center[right]) / 2) / width,
            ]
        )
    return np.stack(values, axis=1).astype("f"), center


def synthetic(trace, width, rng, shift):
    altered = trace.copy()
    n = trace.shape[1]
    length = rng.integers(1, max(2, n // 3))
    start = rng.integers(2, n - length - 1)
    end = start + length
    target = np.zeros(n, "f")
    if shift == 2:
        factor = rng.uniform(1.4, 2.4)
        altered[0, start:end] *= factor
        altered[2, start:end] *= factor
        target[start:end] = 1
    elif shift:
        altered[1, end:] += rng.choice([-1, 1]) * rng.uniform(0.8, 2.5) * width
        target[end - 1 : end + 1] = 1
    else:
        altered[:, start:end] = 0
        target[start:end] = 1
    return altered, target


@torch.random.fork_rng(devices=[])
def train(traces, width, seed, shifts):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    xs = []
    ys = []
    for trace in traces:
        for i in range(4):
            edited, y = synthetic(
                trace, width, rng, i % 3 if shifts == 2 else shifts and i % 2
            )
            x, _ = features(edited, width)
            ids = np.r_[
                rng.choice(np.flatnonzero(y), 16),
                rng.choice(np.flatnonzero(y == 0), 32),
            ]
            xs.append(x[ids])
            ys.append(y[ids])
    x = torch.from_numpy(np.vstack(xs))
    y = torch.from_numpy(np.concatenate(ys))
    net = nn.Sequential(nn.Linear(x.shape[1], 32), nn.SiLU(), nn.Linear(32, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.015)
    for _ in range(160):
        loss = nn.functional.binary_cross_entropy_with_logits(net(x).flatten(), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


@torch.no_grad()
def scores(trace, width, nets):
    x, center = features(trace, width)
    values = {"absence": -x[:, 0], "jump": np.maximum(x[:, 4], x[:, 5])}
    for key, net in nets.items():
        values[key] = net(torch.from_numpy(x)).flatten().numpy()
    return values, center


def outline(active, index, v, center, width):
    ids = index.clip(0, len(center) - 1)
    valid = (index >= 0) & (index < len(center))
    return valid & active[ids] & (np.abs(v - center[ids]) <= width)


def adjacent(active):
    return active & (np.r_[False, active[:-1]] | np.r_[active[1:], False])


def review(images, rows, nt, seed):
    baseline = relation.review(images, rows, nt, seed)
    cut = (
        np.median(
            [
                cv.threshold(np.ptp(x, axis=-1), 0, 255, cv.THRESH_OTSU)[0]
                for x in images[:nt]
            ]
        )
        / 2
    )
    traces = [profile(im, row, cut)[0] for im, row in zip(images, rows, strict=True)]
    width = float(np.median(np.concatenate([t[0] for t in traces[:nt]])))
    if width <= 0:
        raise ValueError("No recurring colored link")
    nets = {
        "erase": train(traces[:nt], width, seed, False),
        "joint": train(traces[:nt], width, seed, True),
    }
    limits = {}
    for trace in traces:
        values, _ = scores(trace, width, nets)
        for key, x in values.items():
            limits[key] = max(limits.get(key, -np.inf), x.max())

    clean = [
        profile(im, row, cut, True)[0] for im, row in zip(images, rows, strict=True)
    ]
    extra = {
        "clean": train(clean[:nt], width, seed, True),
        "overlap": train(clean[:nt], width, seed, 2),
    }
    bounds = {}
    for trace in clean:
        values, _ = scores(trace, width, extra)
        values["wide"] = trace[0]
        for key, x in values.items():
            bounds[key] = max(bounds.get(key, -np.inf), x.max())

    def inspect(image, row, prior, surface=False):
        old = baseline(image, row, prior, surface)["specific"]
        masks = dict.fromkeys(
            (
                "prior",
                *limits,
                "union",
                "clean",
                "overlap",
                "geometry",
                "supported",
                "learned",
            ),
            old,
        )
        if surface or old.any() or len(row) != 2:
            return masks
        sampled = profile(image, row, cut)
        if sampled is None:
            return masks
        trace, index, v = sampled
        values, center = scores(trace, width, nets)
        for key, x in values.items():
            masks[key] = outline(x > limits[key], index, v, center, width)
        masks["union"] = masks["joint"] | masks["absence"] | masks["jump"]
        clean_trace, _, _ = profile(image, row, cut, True)
        values, center = scores(clean_trace, width, extra)
        values["wide"] = clean_trace[0]
        active = {k: x > bounds[k] for k, x in values.items()}
        simple = active["absence"] | active["jump"] | active["wide"]
        for key, selected in (
            ("clean", active["clean"]),
            ("overlap", active["overlap"]),
            ("geometry", simple),
            ("supported", adjacent(simple)),
            ("learned", adjacent(active["overlap"] | active["clean"])),
        ):
            masks[key] = outline(selected, index, v, center, width)
        return masks

    return inspect


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in relation.body.run(list(map(Path, sys.argv[1:])), review=review):
        print(line, flush=True)
