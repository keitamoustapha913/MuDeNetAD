"""Learn body occupancy and compare physical and colored support inventories."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .bridge import ends
from .constellation import chroma
from .discovery import feature_modes
from .site_support import boxes


def features(im):
    x = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    c = chroma(im).astype("f")
    values = [x, c]
    for width in (5, 13, 25):
        a = cv.blur(x, (width, width))
        values.extend(
            [
                a,
                np.sqrt((cv.blur(x * x, (width, width)) - a * a).clip(0)),
                cv.blur(c, (width, width)),
                cv.blur((x < 35).astype("f"), (width, width)),
            ]
        )
    return np.stack(values, -1)


def outline(shape, rect, factor=1):
    x, y, w, h, ang = rect
    m = np.zeros(shape, "uint8")
    cv.fillConvexPoly(
        m, np.rint(cv.boxPoints(((x, y), (w * factor, h * factor), ang))).astype("i"), 1
    )
    return m > 0


def frame(im, found):
    return im.swapaxes(0, 1).copy() if found[1] else im


def sample(train, found):
    rng = np.random.default_rng(42)
    pairs = []
    rows = []
    for im in train:
        im = frame(im, found)
        bodies = boxes(im, found[0])
        color = ends(im, found[0])
        if len(bodies) != 2 or len(color) != 2:
            continue
        pairs.append(
            [[b[0] / im.shape[1], b[2], b[3], v[3]] for b, v in zip(bodies, color)]
        )
        f = features(im)
        inside = np.logical_or.reduce([outline(im.shape[:2], r, 0.65) for r in bodies])
        far = ~np.logical_or.reduce([outline(im.shape[:2], r, 1.4) for r in bodies])
        rows.append([rng.choice(f[m], 256) for m in (far, inside)])
    if len(rows) < 0.9 * len(train):
        return None
    return np.array(pairs), np.stack(rows)


def fit(samples, seed):
    pairs, rows = samples
    center = np.median(pairs[:, :, 0], 0)
    spread = np.max(abs(pairs[:, :, 0] - center), 0)
    if np.diff(center)[0] <= sum(spread):
        return None
    x = torch.from_numpy(rows).flatten(0, 2)
    y = torch.arange(2).repeat_interleave(rows.shape[2]).repeat(len(rows)).float()
    mean = x.mean(0)
    std = x.std(0).clip(min=0.001)
    x = (x - mean) / std
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(x.shape[1], 24),
            nn.SiLU(),
            nn.Linear(24, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(400):
            j = torch.randint(len(x), (512,))
            loss = nn.functional.binary_cross_entropy_with_logits(net(x[j])[:, 0], y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
    sizes = pairs[:, :, 3].reshape(-1, 1)
    labels = feature_modes(sizes.astype(float), seed)
    bands = np.array(
        [
            [
                sizes[labels == j].min(),
                sizes[labels == j].max(),
                np.median(pairs[:, :, 2].ravel()[labels == j]),
            ]
            for j in np.unique(labels)
        ]
    )
    return net.eval(), mean, std, center, spread, pairs, bands


def candidate(im, found, model):
    _, _, _, center, spread, pairs, bands = model
    body = boxes(im, found[0])
    if len(body) < 2:
        return None
    positions = np.array([b[0] for b in body]) / im.shape[1]
    near = np.abs(positions[:, None] - center) <= spread
    if not (near.sum(0) == 1).all():
        return None
    extra = np.flatnonzero(~near.any(1))
    if len(extra) == 1:
        rect = body[extra[0]]
        return ("small" if rect[2] < pairs[:, :, 1].min() else "extra"), rect
    if len(body) != 2:
        return None
    color = ends(im, found[0])
    if len(color) == 1:
        x = color[0][0] + color[0][2] / 2
        return "bare", body[int(abs(positions * im.shape[1] - x).argmax())]
    if len(color) == 2:
        for b, v in zip(body, color):
            lo, hi, _ = bands[np.abs(bands[:, 2] - b[3]).argmin()]
            if v[3] > hi and v[3] - hi > hi - lo:
                return "length", b
    return None


@torch.no_grad()
def proposals(image, found, model):
    im = frame(image, found)
    choice = candidate(im, found, model)
    if choice is None:
        return None
    kind, rect = choice
    net, mean, std, *_ = model
    raw = outline(im.shape[:2], rect)
    roi = outline(im.shape[:2], rect, 1.25)
    f = torch.from_numpy(features(im)[roi])
    prob = np.zeros(raw.shape, "f")
    prob[roi] = net((f - mean) / std)[:, 0].sigmoid().numpy()
    masks = [raw]
    for level in (0.25, 0.5, 0.75):
        fg = (prob > level).astype("uint8")
        fg = cv.morphologyEx(fg, cv.MORPH_CLOSE, np.ones((7, 7), "uint8"))
        count, labels = cv.connectedComponents(fg)
        if count > 1:
            label = np.bincount(labels[raw], minlength=count)[1:].argmax() + 1
            fg = (labels == label).astype("uint8")
        masks.append(fg > 0)
    for radius in (3, 5, 7):
        k = 2 * radius + 1
        masks.append(
            cv.dilate(
                masks[1].astype("uint8"),
                cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k)),
            )
            > 0
        )
    pairs = model[5]
    y, x = np.nonzero(masks[1])
    if len(x):
        w, h = np.percentile(pairs[:, :, 1], 10), rect[3]
        cx, cy = np.mean(x), np.mean(y)
        masks.append(outline(raw.shape, (cx, cy, w, h, rect[4])))
    else:
        masks.append(raw)
    return kind, [m.T if found[1] else m for m in masks]


def select(kind, prior, areas, index=5):
    """Keep specific existing warnings on objects smaller than a normal body."""
    if kind == "small":
        return 0 if not prior or prior > 2 * areas[0] else None
    return index if areas[index] else 0


def inspect(train, val, photos, prior, seed):
    from .bridge import discover

    found = discover(train, seed)
    samples = sample(train, found) if found is not None else None
    model = fit(samples, int(seed)) if samples is not None else None
    if model is None or any(
        candidate(frame(im, found), found, model) is not None for im in val
    ):
        yield from prior
        return
    for im, old in zip(photos, prior, strict=True):
        rec = proposals(im, found, model)
        if rec is None:
            yield old
            continue
        kind, masks = rec
        j = select(kind, int(old.sum()), [int(m.sum()) for m in masks])
        yield old if j is None else masks[j]
