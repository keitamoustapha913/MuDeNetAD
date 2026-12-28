"""Align separated supports and learn repeated color structure from normal views."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .bridge import discover
from .constellation import chroma


def boxes(im, cut):
    size = round(min(im.shape[:2]) ** 0.5)
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    bw = np.uint8(gray > cut / 2)
    for op, k in [(cv.MORPH_CLOSE, size // 3 + 1), (cv.MORPH_OPEN, 2 * size + 1)]:
        bw = cv.morphologyEx(bw, op, np.ones((k, k), "uint8"))
    rects = []
    for cnt in cv.findContours(bw, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        (x, y), (w, h), angle = cv.minAreaRect(cnt)
        if angle > 45:
            angle -= 90
            w, h = h, w
        if angle < -45:
            angle += 90
            w, h = h, w
        if w * h > size**2 * 5:
            rects.append((x, y, w, h, angle))
    return sorted(rects)


def view(im, rect):
    x, y, w, h, angle = rect
    mat = cv.getRotationMatrix2D((x, y), angle, 1)
    mat[:, 2] += [(round(w) - 1) / 2 - x, (round(h) - 1) / 2 - y]
    return cv.warpAffine(im, mat, (round(w), round(h))), mat


def views(im, found):
    cut, axis = found
    frame = im.swapaxes(0, 1).copy() if axis else im
    rects = boxes(frame, cut)
    if len(rects) != 2:
        return []
    items = []
    for i, rect in enumerate(rects):
        patch, mat = view(frame, rect)
        mask = cv.resize(
            (chroma(patch) > cut).astype("f"), (64, 64), interpolation=cv.INTER_AREA
        )
        items.append((mask[:, ::-1] if i else mask, patch.shape[:2], mat, i))
    return items


def fit(train, found, seed, steps=250):
    examples = [v for im in train for v in views(im, found)]
    if len(examples) < 1.6 * len(train):
        return None
    x = np.stack([v[0] for v in examples])
    sizes = np.array([v[1] for v in examples])
    profile = x.mean((0, 1))
    columns = np.flatnonzero(profile > 0.25 * profile.max())
    if not len(columns):
        return None
    rows = x.mean(2)
    bounds = np.percentile(sizes, [1, 99], axis=0)
    rng = np.random.default_rng(seed)
    y = np.arange(64)
    targets = []
    inputs = []
    for row in rows:
        center = rng.integers(8, 56)
        width = rng.uniform(5, 15)
        for mask in (np.zeros(64, bool), abs(y - center) < width, np.ones(64, bool)):
            scaled = row.copy()
            scaled[mask] *= rng.uniform(0.1, 0.55)
            inputs.append(scaled)
            targets.append(mask)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        z = torch.tensor(np.stack(inputs))[:, None]
        target = torch.tensor(np.stack(targets), dtype=torch.float32)
        net = nn.Sequential(
            nn.Conv1d(1, 12, 7, padding=3),
            nn.SiLU(),
            nn.Conv1d(12, 16, 7, padding=3),
            nn.SiLU(),
            nn.Conv1d(16, 1, 7, padding=3),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(steps):
            i = torch.randint(len(z), (64,))
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(z[i])[:, 0], target[i]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return (
        net.eval(),
        bounds,
        columns.min(),
        columns.max() + 1,
        float(np.median(rows.mean(1))),
    )


@torch.no_grad()
def proposal(im, found, model):
    net, bounds, left, right, normal = model
    items = views(im, found)
    if not items:
        return None
    if any(
        (shape < bounds[0] * 0.85).any() or (shape > bounds[1] * 1.15).any()
        for _, shape, _, _ in items
    ):
        return None
    profiles = np.stack([v[0].mean(1) for v in items])
    probs = net(torch.from_numpy(profiles[:, None]))[:, 0].sigmoid().numpy()
    mean = np.stack([np.convolve(p, np.ones(7) / 7, "valid") for p in probs])
    j = mean.max(1).argmax()
    m, shape, mat, flip = items[j]
    score = float(mean[j].max())
    fraction = float(m.mean() / normal)
    axis = found[1]
    result = []
    for whole in (False, True):
        grid = np.ones_like(m)
        if not whole:
            grid[:] = 0
            grid[probs[j] > 0.5, left:right] = 1
            if flip:
                grid = grid[:, ::-1]
        a = cv.resize(grid, shape[::-1])
        out = (
            cv.warpAffine(
                a,
                mat,
                im.shape[:2] if axis else im.shape[1::-1],
                flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
            )
            > 0.5
        )
        result.append(out.T if axis else out)
    return score, fraction, float((probs[j] > 0.5).mean()), result


def thickness(im, found):
    cut, axis = found
    frame = im.swapaxes(0, 1) if axis else im
    half = frame.shape[1] // 2
    radius = max(1, frame.shape[1] // 8)
    occupancy = (chroma(frame[:, half - radius : half + radius]) > cut / 2).sum(0)
    return float(np.percentile(occupancy, 90))


def select(score, limit, coverage, thick, maximum, method="guarded"):
    if score <= limit or (method == "guarded" and thick > maximum):
        return None
    if method == "whole":
        return 1
    if method == "local":
        return 0
    if method not in ("guarded", "adaptive"):
        raise ValueError("Invalid policy")
    return int(coverage > 0.5)


def inspect(train, val, photos, prior, seed):
    found = discover(train, seed)
    model = fit(train, found, seed) if found is not None else None
    if model is None:
        yield from prior
        return
    scores = [p[0] for im in val if (p := proposal(im, found, model)) is not None]
    if len(scores) < 0.8 * len(val) or not scores:
        yield from prior
        return
    limit = max(scores)
    maximum = max(thickness(im, found) for im in val)
    for im, old in zip(photos, prior, strict=True):
        rec = proposal(im, found, model)
        if rec is not None:
            score, _, coverage, masks = rec
            idx = select(score, limit, coverage, thickness(im, found), maximum)
            if idx is not None:
                yield masks[idx]
                continue
        yield old
