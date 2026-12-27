"""Learn relationships among local brightness, color, fine texture and position."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def describe(im):
    x = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    b, g, r = cv.split(im.astype("f"))

    def pool(v):
        return cv.blur(v, (15, 15))[2::5, 2::5]

    y, z = np.indices(x.shape, dtype="f")
    a = pool(x)
    high = cv.dilate(x, np.ones((15, 15), np.uint8))[2::5, 2::5]
    low = cv.erode(x, np.ones((15, 15), np.uint8))[2::5, 2::5]
    gx = cv.Sobel(x, cv.CV_32F, 1, 0)
    gy = cv.Sobel(x, cv.CV_32F, 0, 1)
    mag = cv.magnitude(gx, gy)
    align = cv.magnitude(pool(gx * gx - gy * gy), pool(2 * gx * gy)) / (
        pool(mag * mag) + 1
    )
    return np.stack(
        [
            a,
            high,
            low,
            np.sqrt((pool(x * x) - a * a).clip(0)),
            pool(r - g),
            pool(b - g),
            pool(abs(r - g)),
            pool(abs(b - g)),
            pool(abs(x - cv.blur(x, (3, 3)))),
            pool(abs(x - cv.blur(x, (7, 7)))),
            pool(mag),
            align,
            pool(y),
            pool(z),
        ],
        -1,
    )


def fit(samples, seed):
    torch.manual_seed(seed)
    x = torch.from_numpy(samples).flatten(0, -2)
    mean = x.mean(0)
    scale = x.std(0).clip(min=0.01)
    x = (x - mean) / scale
    model = nn.Sequential(
        nn.Linear(x.size(1), 64),
        nn.SiLU(),
        nn.Linear(64, 64),
        nn.SiLU(),
        nn.Linear(64, 1),
    )
    optim = torch.optim.Adam(model.parameters(), lr=0.004)
    for step in range(1200):
        batch = x[torch.randint(len(x), (1024,))]
        wrong = batch.clone()
        group = torch.randint(4, (len(batch),))
        for i, (l, h) in enumerate(((0, 4), (4, 8), (8, 12), (12, 14))):
            mask = group == i
            wrong[mask, l:h] = batch.roll(1, 0)[mask, l:h]
        a, b = model(torch.cat([batch, wrong])).chunk(2)
        loss = nn.functional.softplus(a).mean() + nn.functional.softplus(-b).mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
    return model, mean, scale


@torch.no_grad()
def score(net, v):
    model, mean, scale = net
    raw = model((torch.from_numpy(v) - mean) / scale).squeeze(-1).numpy()
    return cv.GaussianBlur(np.logaddexp(raw, 0), (5, 5), 1)


def maps(nets, im):
    v = describe(im)
    return np.stack([score(net, v) for net in nets])


def pooled(f):
    return np.stack([cv.blur(f, (i, i)) for i in (1, 9, 19)])


def clusters(f):
    count, labels = cv.connectedComponents((f > 0.25).astype("uint8"))
    if count == 1:
        return 0.0, np.zeros_like(f)
    weight = np.bincount(labels.ravel(), weights=(f - 0.25).clip(0).ravel())
    best = weight.argmax()
    return float(weight[best]), np.where(labels == best, f, 0)


def pooled_calibration(nets, validation):
    ref = np.stack([maps(nets, im) for im in validation])
    peak = ref.max((0, 2, 3)).clip(0.001)
    means = (ref / peak[None, :, None, None]).mean(1)
    limits = np.stack([pooled(f) for f in means]).max((0, 2, 3))
    mass = max(clusters(f)[0] for f in means)
    return peak, limits, max(mass, 0.001)


def grouped(nets, cal, im):
    peak, limits, mass = cal
    base = maps(nets, im) / peak[:, None, None]
    f = base.mean(0)
    ratios = pooled(f).max((1, 2)) / limits
    weight, component = clusters(f)
    return base.max((1, 2)), np.append(ratios, weight / mass), f, component


def select(scores, prior, size, method="scale"):
    peak, medium, broad, _mass = scores
    if not size:
        return False
    if method == "peak":
        return not prior and peak > 1
    if method == "broad":
        return not prior and broad > 1
    if method not in ("scale", "strict", "unbuffered", "blank", "replace"):
        raise ValueError("Unknown selection method")
    if max(scores) <= {"scale": 1.05, "strict": 1.1}.get(method, 1):
        return False
    if method == "replace":
        return True
    if not prior:
        return True
    if method == "blank":
        return False
    if peak <= 1:
        return False
    if medium > peak and prior < size < 2 * prior:
        return True
    return broad < 1 and 2 * size < prior


def inspect(train, val, photos, prior):
    from .site_route import discover_route

    if discover_route(train, val)[0] != "mobile":
        yield from prior
        return
    samples = np.stack([describe(im)[::2, ::2] for im in train])
    nets = [fit(samples, s) for s in (42, 7)]
    cal = pooled_calibration(nets, val)
    for im, old in zip(photos, prior, strict=True):
        _, ratios, f, component = grouped(nets, cal, im)
        mask = cv.resize(component, im.shape[1::-1]) > 0.25 * f.max()
        yield mask if select(ratios, int(old.sum()), int(mask.sum())) else old
