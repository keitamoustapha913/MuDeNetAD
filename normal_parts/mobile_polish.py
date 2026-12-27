"""Refine coarse warnings using corrupted outlines from normal photographs."""

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .mobile_copy import SurfaceNet, channels
from .mobile_residue import grow
from .texture_residual import hull


def corrupt(mask, rng):
    prior = mask > 0.5
    if rng.random() < 0.5 and prior.any():
        prior = hull(prior)
    d = int(rng.integers(-4, 9))
    op = cv.dilate if d >= 0 else cv.erode
    rough = op(np.uint8(prior), np.ones((2 * abs(d) + 1,) * 2, "B"))
    x, y = rng.integers(-5, 6, 2)
    return cv.warpAffine(rough, np.float32([[1, 0, x], [0, 1, y]]), rough.shape[::-1])


def learn(train, region, seed, steps=650):
    bank = []
    for im in train:
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        diff = abs(gray.astype("f") - cv.GaussianBlur(gray, (9, 9), 2))
        edge = cv.blur(diff, (5, 5))
        active = ((gray > 130) | (edge > 7)) & region
        filled = cv.morphologyEx(np.uint8(active), cv.MORPH_CLOSE, np.ones((7, 7), "B"))
        _, labels, stats, _ = cv.connectedComponentsWithStats(filled)
        for j, (u, v, w, h, size) in enumerate(stats[1:], 1):
            if size < 500 or size > 6000:
                continue
            if min(u, v, gray.shape[0] - v - h, gray.shape[1] - u - w) < 40:
                continue
            i, l = np.where(labels[v : v + h, u : u + w] == j)
            bank.append((gray, labels, j, i + v, l + u))
    _, _, w, h = cv.boundingRect(np.uint8(region))
    n = 72
    if not bank or min(w, h) < n:
        raise ValueError("Insufficient object examples or foreground")
    rng = np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = SurfaceNet(3).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for step in range(steps):
            if step == steps * 4 // 5:
                opt.param_groups[0]["lr"] = 0.0006
            batch = []
            targets = []
            for _ in range(16):
                g, labels, j, i, l = bank[rng.integers(len(bank))]
                idx = rng.integers(len(i))
                u, v = l[idx] - 36, i[idx] - 36
                gray = g[v : v + n, u : u + n]
                target = np.float32(labels[v : v + n, u : u + n] == j)
                gray = np.uint8(
                    np.clip(
                        gray.astype("f") * rng.uniform(0.4, 1.3) + rng.uniform(-20, 25),
                        0,
                        255,
                    )
                )
                batch.append(channels(gray, corrupt(target, rng)))
                targets.append(target)
            pred = net(torch.from_numpy(np.stack(batch)))
            truth = F.avg_pool2d(torch.from_numpy(np.stack(targets)), 2)
            loss = F.binary_cross_entropy_with_logits(pred, truth)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def cut(im, prior, d):
    x, y, w, h = cv.boundingRect(np.uint8(prior))
    sl = np.s_[max(0, y - 18) : y + h + 18, max(0, x - 18) : x + w + 18]
    a = prior[sl]
    mask = np.uint8(grow(a, 11)) * 2
    mask[a] = 3
    mask[~grow(~a, d * 2 + 1)] = 1
    cv.setRNGSeed(42)
    cv.grabCut(im[sl], mask, None, None, None, 4, cv.GC_INIT_WITH_MASK)
    out = np.zeros_like(prior)
    out[sl] = mask % 2
    return out


@torch.no_grad()
def response(net, im, prior):
    x, y, w, h = cv.boundingRect(np.uint8(prior))
    # Preserve the stride-four alignment of the encoder.
    sl = np.s_[
        max(0, y - 32) // 4 * 4 : (y + h + 35) // 4 * 4,
        max(0, x - 32) // 4 * 4 : (x + w + 35) // 4 * 4,
    ]
    a = channels(cv.cvtColor(im[sl], cv.COLOR_BGR2GRAY), prior[sl])
    f = np.full(prior.shape, -np.inf, "f")
    views = []
    for i in range(4):
        view = np.rot90(a, i).copy()
        views.append(np.rot90(cv.resize(net.raw(view), view.shape[1::-1]), -i))
    f[sl] = np.mean(views, 0)
    f[~grow(prior, 13)] = -np.inf
    return f


def proposals(net, im, prior):
    if not prior.any():
        raise ValueError("Expected a nonempty mobile warning")
    field = response(net, im, prior)
    radius = cv.distanceTransform(np.uint8(prior), cv.DIST_L2, 5).max()
    colour = cut(im, prior, max(2, round(0.3 * radius)))
    return {
        "colour": colour,
        "neural": field > 0,
        "protected": colour | ((field > 5) & prior),
        "inside": colour & prior,
        "trim": prior & (field > -2),
    }


def choose(sizes, source, mode="full"):
    before = sizes["before"]
    if mode in sizes:
        return mode
    # Hull and padded proposals already include a margin. Stride-four
    # predictions may need to grow to follow the true edge.
    inside = sizes["inside"]
    if source != "copy" and 10 * inside < 9 * sizes["colour"]:
        return "trim" if sizes["trim"] and mode != "geometry" else "before"
    if 3 * inside < 2 * before and (
        mode in ("conservative", "geometry") or inside < sizes["neural"]
    ):
        return "before"
    return "protected" if mode == "restore" else "colour"


def predict(net, im, prior, source):
    if source not in ("net", "copy", "fragment") or not prior.any():
        return prior
    opts = {"before": prior, **proposals(net, im, prior)}
    return opts[choose({k: int(v.sum()) for k, v in opts.items()}, source)]
