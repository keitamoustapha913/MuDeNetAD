"""Learn the extent of simulated highlights in a smooth recurring region."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .blemish import region


def sat(im):
    return cv.cvtColor(im, cv.COLOR_BGR2HSV)[:, :, 1]


def ridgemap(im, reg, cut, r=5):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    a = cv.GaussianBlur(gray, (3, 3), 0.65)
    c = sat(im)
    safe = cv.erode(np.uint8(reg & (c < cut)), np.ones((2 * r + 1, 2 * r + 1), "B"))
    x = np.maximum(0, np.minimum(a - np.roll(a, r, 1), a - np.roll(a, -r, 1)))
    y = np.maximum(0, np.minimum(a - np.roll(a, r, 0), a - np.roll(a, -r, 0)))
    smooth = cv.erode(gray, (np.ones((9, 9), "B")))
    safe[:r] = safe[-r:] = 0
    safe[:, :r] = safe[:, -r:] = 0
    return np.minimum(16, np.maximum(x, y)) * safe * smooth / 255


def features(field, w):
    return np.stack(
        [cv.blur(field, (s, s)) for s in (w // 6, w // 3, w // 2, w, 2 * w)], -1
    )


def samples(train, reg, cut, w, seed):
    rng = np.random.default_rng(seed)
    X = []
    Y = []
    for im in train:
        support = reg & (sat(im) < cut)
        y, x = np.nonzero(cv.erode(np.uint8(support), np.ones((11, 11), "B")))
        if not len(x):
            continue
        j = rng.integers(len(x))
        mask = np.zeros(reg.shape, "B")
        axes = tuple(map(int, rng.uniform(0.2, 0.8, 2) * w))
        cv.ellipse(
            mask, (int(x[j]), int(y[j])), axes, rng.uniform(0, 180), 0, 360, 1, -1
        )
        t = (mask > 0) & support
        h, b = reg.shape
        noise = cv.resize(
            rng.standard_normal((h // 6, b // 6)).astype("f"),
            (b, h),
            interpolation=cv.INTER_CUBIC,
        )
        light = np.maximum(0, noise - rng.uniform(0, 1)) * rng.uniform(6, 35)
        alt = cv.add(
            im, cv.cvtColor(np.uint8(np.clip(light * t, 0, 255)), cv.COLOR_GRAY2BGR)
        )
        field = ridgemap(alt, reg, cut)
        ids = rng.choice(np.flatnonzero(support), 256)
        X.append(features(field, w).reshape(-1, 5)[ids])
        Y.append(t.ravel()[ids])
    if not X:
        return None
    return torch.tensor(np.concatenate(X)), torch.tensor(
        np.concatenate(Y), dtype=torch.float32
    )


def fit(X, Y, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(5, 16), nn.ReLU(), nn.Linear(16, 1), nn.Flatten(0))
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    for i in range(600):
        ids = torch.randint(len(X), (512,))
        loss = nn.functional.binary_cross_entropy_with_logits(net(X[ids]), Y[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def predict(net, v, w, support):
    out = np.zeros(v.shape, bool)
    if support.any():
        z = features(v, w)
        with torch.no_grad():
            logits = net(torch.from_numpy(z[support])).numpy()
        out[support] = logits > logits.max() - 3.5
    return out


def learn(train, val, seed):
    reg = region(train)
    if reg is None or min(reg.shape) < 6 or reg.sum() < 324:
        return lambda im: np.zeros(im.shape[:2], bool)
    cut = cv.threshold(
        np.concatenate([sat(im)[reg][::20] for im in train[::4]]), 0, 1, cv.THRESH_OTSU
    )[0]
    if not cut:
        return lambda im: np.zeros(im.shape[:2], bool)
    w = round(np.sqrt(reg.sum()) / 3)

    def peak(field):
        return cv.blur(field, (w, w)).max()

    limit = max(peak(ridgemap(im, reg, cut)) for im in val)
    examples = samples(train, reg, cut, w, seed)
    if examples is None:
        return lambda im: np.zeros(im.shape[:2], bool)
    with torch.random.fork_rng(devices=[]):
        net = fit(*examples, seed)

    def inspect(im):
        v = ridgemap(im, reg, cut)
        if peak(v) <= limit:
            return np.zeros(v.shape, bool)
        return predict(net, v, w, reg & (sat(im) < cut))

    return inspect


def supplement(inspect, image, previous):
    """Use only on the material route, after all existing inspections."""
    return previous if previous.any() else inspect(image)
