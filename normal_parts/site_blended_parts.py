"""Learn faint residual foreground by blending normal parts into normal backgrounds."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def channels(g):
    g = g.astype("f")
    small = cv.GaussianBlur(g, (5, 5), 1)
    high = g - small
    mid = small - cv.blur(g, (13, 13))
    return np.stack(
        [
            cv.resize(
                z, (g.shape[1] // 3, g.shape[0] // 3), interpolation=cv.INTER_AREA
            )
            for z in (g / 100 - 1, abs(high) / 6, abs(mid) / 15, mid / 20)
        ],
        0,
    )


def synthesize(images, pairs, points, views, patterns, region, seed):
    rng = np.random.default_rng(seed)
    inputs = []
    targets = []
    for im, pair, pts, patches in zip(images, pairs, points, views, strict=True):
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        empty = region.astype("B")
        for a, b in np.rint(pair).astype(int):
            cv.line(empty, a, b, 0, 50)
        centers = np.rint(
            (pts[:-1, :2] + 0.5) * im.shape[1::-1] / [256, 192] - 0.5
        ).astype(int)
        if not len(centers):
            continue
        for c in centers:
            cv.circle(empty, c, 30, 0, -1)
        dist = cv.distanceTransform(empty, cv.DIST_L2, 3)
        valid = np.array(np.where(dist > 16)).T
        if len(valid) == 0:
            continue
        # Alternate compact and elongated positives. Keep the last crop unmodified.
        for k in range(6):
            y, x = valid[rng.integers(len(valid))]
            base = gray[y - 36 : y + 36, x - 36 : x + 36].astype("f")
            ok = empty[y - 36 : y + 36, x - 36 : x + 36]
            if base.shape != (72, 72):
                continue
            if k % 2:
                source = patches[int(k == 1)]
                mask = patterns[int(k == 1)].astype("f")
                center = (rng.uniform(12, 50), 24.0)
                size = rng.uniform(0.8, 1.6)
            else:
                cx, cy = centers[rng.integers(len(centers))]
                source = cv.getRectSubPix(gray, (53, 53), (int(cx), int(cy)))
                mask = cv.threshold(source, 0, 1, cv.THRESH_OTSU)[1].astype("f")
                center = (26.0, 26.0)
                size = rng.uniform(0.65, 1.4)
            matrix = cv.getRotationMatrix2D(center, rng.uniform(0, 360), size)
            matrix[:, 2] += 36 - np.array(center) + rng.uniform(-12, 12, 2)
            obj = cv.warpAffine(source.astype("f"), matrix, (72, 72))
            m = cv.warpAffine(mask, matrix, (72, 72))
            alpha = rng.uniform(0.08, 1.0) if k < 5 else 0.0
            if rng.random() < 0.25:
                obj = obj * 0.18
            blend = cv.GaussianBlur(m, (5, 5), rng.uniform(0.4, 1.5)) * alpha
            out = base * (1 - blend) + obj * blend
            inputs.append(channels(out))
            label = cv.resize(
                m if alpha else m * 0, (24, 24), interpolation=cv.INTER_AREA
            )
            label[cv.resize(ok, (24, 24), interpolation=0) == 0] = -1
            targets.append(label)
    if not inputs:
        return None
    return np.stack(inputs), np.stack(targets)


@torch.random.fork_rng(devices=[])
def fit(data, seed, steps=400):
    torch.manual_seed(seed)
    x, y = map(torch.tensor, data)
    net = nn.Sequential(
        nn.Conv2d(4, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 16, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 12, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(12, 1, 1),
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.004)
    for _ in range(steps):
        ids = torch.randint(len(x), (24,))
        z = net(x[ids])[:, 0]
        valid = y[ids] >= 0
        loss = nn.functional.binary_cross_entropy_with_logits(z[valid], y[ids][valid])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def predict(net, im):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    score = net(torch.tensor(channels(g)[None]))[0, 0].sigmoid().numpy()
    return cv.resize(score, im.shape[1::-1])


def candidate(net, im, ex, region, margin=32):
    p = predict(net, im)
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    t = cv.blur(abs(g - cv.blur(g, (5, 5))), (7, 7))
    core = (
        cv.erode(region.astype("B"), np.ones((2 * margin + 1, 2 * margin + 1), "B")) > 0
    )
    eligible = (ex == 0) & region
    # score only within enclosure, grow through surrounding evidence
    seed = (p > 0.5) & eligible & (t > 3.5)
    mask = cv.morphologyEx(np.uint8(seed), cv.MORPH_CLOSE, np.ones((13, 13), "B"))
    count, labels = cv.connectedComponents(mask)
    if count < 2:
        return 0, None
    weight = np.bincount(
        labels.ravel(), weights=(np.clip(t - 3, 0, 6) * p * core * eligible).ravel()
    )
    k = weight[1:].argmax() + 1
    m = cv.dilate(np.uint8(labels == k), np.ones((9, 9), "B")) > 0
    m &= eligible & (p > 0.19)
    return round(weight[k]), m


def resolve(mask, im, candidate, threshold, bright):
    """Retain an existing length alarm unless the extra material looks faint."""
    weight, extra = candidate
    if weight <= threshold or extra is None or not extra.any():
        return mask
    if mask.any() and im[extra].mean() >= bright:
        return mask
    return extra
