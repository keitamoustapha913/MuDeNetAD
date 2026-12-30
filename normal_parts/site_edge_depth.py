"""Recover inward edge damage using synthetic cuts in healthy silhouettes."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import load_normals, read

POLICIES = ("learned_end", "raw_depth", "learned_depth")
SPAN_POLICIES = ("learned_end", "learned_span_depth", "raw_span_depth")


def profiles(im):
    g = cv.blur(cv.cvtColor(im, cv.COLOR_BGR2GRAY), (3, 3))
    edge = np.concatenate(
        [g[:5].ravel(), g[-5:].ravel(), g[:, :5].ravel(), g[:, -5:].ravel()]
    ).astype("f")
    med = np.median(edge)
    bw = g > med + max(6 * np.median(abs(edge - med)), 6)
    contours = cv.findContours(
        bw.astype("B"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
    )[0]
    if not contours:
        return None
    bw = cv.drawContours(
        np.zeros_like(g), [max(contours, key=cv.contourArea)], -1, 1, -1
    )
    res = []
    for r in range(4):
        z = np.rot90(bw, r)
        d = z.argmax(0)
        valid = np.flatnonzero((d > 0) & (d < len(z) // 3))
        if len(valid) < 64:
            return None
        margin = int(len(valid) * 0.05)
        x = np.arange(valid[margin], valid[-margin])
        t = d[x].astype(float)
        m = (t > 0) & (t < len(z) // 3)
        for _ in range(4):
            if m.sum() < len(t) // 2:
                return None
            line = np.polyval(np.polyfit(x[m], t[m], 1), x)
            m = abs(t - line) < max(3, np.median(abs(t - line)) * 2)
        res.append((x, line, t - line))
    return res


def bank(rows):
    return np.array(
        [
            [
                cv.resize(a.reshape(1, -1), (256, 1), interpolation=cv.INTER_AREA)[0]
                for _, _, a in row
            ]
            for row in rows
        ],
        dtype="f",
    )


@torch.random.fork_rng(devices=[])
def fit_depth(bank, seed):
    torch.manual_seed(seed)
    x = torch.from_numpy(bank.reshape(-1, 256))
    net = nn.Sequential(
        nn.Conv1d(1, 8, 7, padding=3),
        nn.SiLU(),
        nn.Conv1d(8, 8, 7, padding=9, dilation=3),
        nn.SiLU(),
        nn.Conv1d(8, 8, 7, padding=18, dilation=6),
        nn.SiLU(),
        nn.Conv1d(8, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(350):
        clean = x[torch.randint(len(x), (32,))]
        center, width, height = torch.rand(3, 32, 1)
        dist = (torch.arange(256) - center * 256) / (width * 48 + 5)
        cut = (1 - dist.square()).relu() * (height * 24 - 4).relu()
        loss = F.smooth_l1_loss(
            net(((clean + cut) / 8)[:, None])[:, 0], cut / 8, beta=0.1
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def depths(net, bank):
    return (
        net(torch.from_numpy(bank.reshape(-1, 1, 256)) / 8).numpy().reshape(bank.shape)
        * 8
    )


def edge_span(rows):
    """Average full width at half maximum of the strongest bend on each side."""
    widths = []
    for row in rows:
        for _, _, residual in row:
            peak = int(residual.argmax())
            if residual[peak] <= 0:
                continue
            low = np.flatnonzero(residual <= residual[peak] / 2)
            start = max(low[low < peak], default=-1) + 1
            stop = min(low[low > peak], default=len(residual))
            widths.append(stop - start)
    return round(float(np.mean(widths))) if widths else 1


def strongest(pred, row, span=48):
    # Use the same physical span on every side of the resized photograph.
    candidates = []
    for side, (z, (x, _, _)) in enumerate(zip(pred, row, strict=True)):
        depth = cv.resize(z[None], (len(x), 1))[0]
        average = cv.blur(depth[None], (span, 1))[0]
        center = int(average.argmax())
        candidates.append((average[center], side, center, depth))
    return max(candidates, key=lambda item: item[0])


def outline(shape, row, pred, limit, span=48):
    score, side, center, depth = strongest(pred, row, span)
    if score <= limit or depth[center] <= score / 5:
        return None
    x, line, delta = row[side]
    # Keep only the damaged interval containing the strongest response.
    low = np.flatnonzero(depth <= score / 5)
    start = max(low[low < center], default=-1) + 1
    end = min(low[low > center], default=len(x))
    mask = np.zeros(shape, bool)
    view = np.rot90(mask, side)
    for j in range(start, end):
        edge = round(line[j] + delta[j])
        view[max(0, edge - round(depth[j]) - 1) : edge + 3, x[j]] = True
    return mask if mask.any() else None


def learn(train, validation, seed, *, adaptive=False):
    normal = [r for im in train if (r := profiles(im)) is not None]
    if len(normal) < 8:
        return None
    span = edge_span(normal) if adaptive else 48
    net = fit_depth(bank(normal), seed)
    normal.extend(r for im in validation if (r := profiles(im)) is not None)
    values = bank(normal)
    limits = [
        max(strongest(z, row, span)[0] for z, row in zip(pred, normal, strict=True))
        for pred in (values, depths(net, values))
    ]
    return net, limits, span


def predict(model, image, area):
    if area or model is None:
        return None, None
    row = profiles(image)
    if row is None:
        return None, None
    net, limits, span = model
    raw = bank([row])
    return tuple(
        outline(image.shape[:2], row, pred[0], limit, span)
        for pred, limit in zip((raw, depths(net, raw)), limits, strict=True)
    )


def inspect(root, paths, areas, seed, *, adaptive=False):
    model = learn(
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        seed,
        adaptive=adaptive,
    )
    for path, area in zip(paths, areas, strict=True):
        pair = predict(model, read(path), area)
        yield pair[::-1] if adaptive else pair
