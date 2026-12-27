"""Learn damaged regions of aligned components by attenuating normal texture."""

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .discontinuity import SurfaceNet
from .mobile_extent import locate
from .paired_extent import lengths


def observe(model, im):
    v, g, c = model.length.observe(im, locate(model.detector, im))
    n = lengths(model.length.model.net, v[None])[0]
    z = np.stack([cv.remap(im, np.float32(b), None, cv.INTER_LINEAR) for b in g])
    return z, n, c, np.float32(g[:, [0, -1]][:, :, [0, -1]])


def order(row):
    z, n, _, _ = row
    return z[np.argsort(n)]


def foreground(rows):
    a = np.stack([order(row) for row in rows])
    ref = np.median(a, 0).mean(-1)
    return np.stack([cv.threshold(np.uint8(x), 0, 1, cv.THRESH_OTSU)[1] for x in ref])


def features(a, mask):
    g = cv.cvtColor(a, cv.COLOR_BGR2GRAY)
    detail = g.astype("f") - cv.blur(g, (5, 1))
    return np.dstack(
        [g, np.uint8(np.clip(128 + 4 * detail, 0, 255)), np.uint8(mask) * 255]
    )


def example(a, mask, rng):
    y, x = np.where(mask)
    start = rng.integers(x.max() // 5, x.max() - 4)
    stop = min(x.max() + 1, start + rng.integers(8, 36))
    level = rng.integers(y.min() + 3, y.max() - 2)
    target = mask.copy().astype("f")
    target[:, :start] = 0
    target[:, stop:] = 0
    mode = rng.integers(4)
    if mode == 0:
        target[:level] = 0
    if mode == 1:
        target[level:] = 0
    alpha = cv.GaussianBlur(target, (5, 5), rng.uniform(0.4, 1.3)) * rng.uniform(
        0.65, 1
    )
    bg = rng.uniform(30, 90) + rng.normal(0, 3, target.shape)
    out = a + (bg[..., None] - a) * alpha[..., None]
    return np.uint8(np.clip(out, 0, 255)), target


def train(rows, seed, steps=500):
    rng = np.random.default_rng(seed)
    fg = foreground(rows)
    bank = np.stack([order(r) for r in rows])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = SurfaceNet(3).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for step in range(steps):
            if step == steps * 4 // 5:
                opt.param_groups[0]["lr"] = 0.0006
            batch = []
            targets = []
            for j, (k, i) in enumerate(rng.integers([0, 0], [len(bank), 2], (16, 2))):
                a = bank[k, i]
                target = np.zeros_like(fg[i], "f")
                if j % 3:
                    a, target = example(a, fg[i], rng)
                batch.append(features(a, fg[i]))
                targets.append(target)
            pred = net(torch.from_numpy(np.stack(batch)))
            truth = F.avg_pool2d(torch.from_numpy(np.stack(targets)), 2, ceil_mode=True)
            loss = F.binary_cross_entropy_with_logits(pred, truth)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(), fg


@torch.no_grad()
def response(net, fg, row):
    x = np.stack([features(a, mask) for a, mask in zip(order(row), fg, strict=True)])
    return np.stack(
        [
            cv.resize(score, mask.shape[::-1])
            for score, mask in zip(
                net(torch.from_numpy(x)).sigmoid().numpy(), fg, strict=True
            )
        ]
    )


def project(mask, corners, shape):
    h, w = mask.shape
    src = np.float32([[0, 0], [w - 1, 0], [0, h - 1]])
    mat = cv.getAffineTransform(src, corners.reshape(-1, 2)[:3].astype("f"))
    return cv.warpAffine(np.float32(mask), mat, shape[::-1]) > 0.5


def chroma(views, extension):
    values = views[..., extension, :].astype("f")
    return (values - values.mean(-1, keepdims=True)).mean(-2)


def score(field, fg):
    return (field * fg).sum(1)


def calibrate(rows, held, fg, expected, tolerance):
    x = np.arange(fg.shape[2])
    extension = (fg[1] > 0) & (fg[0] == 0) & (x >= expected[0])
    if not extension.any():
        raise ValueError("No distinguishable extension")
    codes = chroma(np.stack([order(row) for row in rows]), extension)
    direction = np.median(codes[:, 1] - codes[:, 0], 0)
    norm = np.linalg.norm(direction)
    if norm < 1e-6:
        raise ValueError("No colour contrast")
    direction /= norm
    cutoff = np.percentile(codes[:, 0] @ direction, 95)
    peaks = [
        score(field, fg).max()
        for row, field in held
        if np.max(abs(np.sort(row[1]) - expected)) <= tolerance
    ]
    if not peaks:
        raise ValueError("No aligned normal pairs")
    return extension, direction, float(cutoff), float(max(peaks))


def proposals(row, field, fg, expected, tolerance, cal, shape):
    extension, direction, cutoff, peak = cal
    z, n, _, grid = row
    scores = score(field, fg)
    colours = chroma(z, extension) @ direction
    evidence = [float(scores.max()), float(colours.max()), sorted(map(int, n))]
    y, x = np.indices(fg.shape[1:])
    center = len(x) // 2
    width = np.median(fg[1, :, expected[0] // 2 : expected[0]].sum(0))
    if np.max(abs(n - expected[0])) <= tolerance and colours.max() > cutoff:
        # A part can appear short because its surface is dim.
        j = colours.argmax()
        a, b = n[j], expected[1]
        idx = 1
    elif np.max(abs(np.sort(n) - expected)) <= tolerance and scores.max() > peak:
        idx, pos = np.unravel_index(scores.argmax(), scores.shape)
        j = np.argsort(n)[idx]
        _, labels = cv.connectedComponents(
            np.uint8(scores[idx, None] > 0.1 * scores.max())
        )
        a, b = np.flatnonzero(labels[0] == labels[0, pos])[[0, -1]]
    else:
        return evidence, {}
    masks = {}
    for name, pad in [("tight", 0), ("half", tolerance // 2), ("full", tolerance)]:
        mask = (abs(y - center) <= round(width / 2) + pad) & (x >= a) & (x <= b)
        masks[name] = project(mask, grid[j], shape)
    masks["raw"] = project(field[idx] > 0.5, grid[np.argsort(n)[idx]], shape)
    return evidence, masks


def choose(evidence, expected, tolerance, areas, prior, mode="full"):
    if not areas or mode == "before":
        return None
    short = max(evidence[2]) <= expected[0] + tolerance
    if mode == "surface" and short or mode == "extension" and not short:
        return None
    if prior > 2 * areas["full"]:
        return None
    return mode if mode in ("tight", "half", "raw") else "full"


def predict(model, net, fg, cal, im, prior):
    row = observe(model, im)
    field = response(net, fg, row)
    length = model.length.model
    evidence, opts = proposals(
        row, field, fg, length.expected, length.tolerance, cal, prior.shape
    )
    key = choose(
        evidence,
        length.expected,
        length.tolerance,
        {k: int(v.sum()) for k, v in opts.items()},
        int(prior.sum()),
    )
    return opts[key] if key and opts[key].any() else prior
