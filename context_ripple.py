"""Recognize unexpected repeating textures added to healthy patches."""

import cv2 as cv
import numpy as np
import torch
from scipy.fft import rfft2
from torch import nn


def patches(im, step=10):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    return np.lib.stride_tricks.sliding_window_view(gray, (48, 48))[::step, ::step]


def overlay(x, rng):
    v, u = np.mgrid[-24:24, -24:24].astype("f")

    def draw(a, b):
        return rng.uniform(a, b, (len(x), 1, 1)).astype("f")

    angle = draw(0, np.pi)
    along = u * np.cos(angle) + v * np.sin(angle)
    across = v * np.cos(angle) - u * np.sin(angle)
    signal = np.cos(along * draw(0.7, 1.9) + draw(0, 2 * np.pi))
    envelope = np.exp(-0.5 * ((across - draw(-6, 6)) / draw(5, 16)) ** 2)
    return np.clip(x + draw(5, 28) * envelope * (signal + draw(0, 1)), 0, 255)


def describe(x):
    x = x.astype("f")
    window = np.outer(np.hanning(48), np.hanning(48)).astype("f")
    z = (
        x[:, 1:-1, 1:-1]
        - (x[:, :-2, 1:-1] + x[:, 2:, 1:-1] + x[:, 1:-1, 2:] + x[:, 1:-1, :-2]) / 4
    )
    power = np.abs(rfft2(z * window[1:-1, 1:-1], s=(48, 48))) ** 2
    radius = np.hypot(np.fft.fftfreq(48)[:, None], np.fft.rfftfreq(48)) * 48
    power[:, (radius < 4) | (radius > 16)] = 0
    f = power.reshape(len(x), -1)
    peak = f.argmax(1)
    strength = f.max(1)
    ratio = strength / (f.sum(1) + 1)
    return np.column_stack(
        [
            x.mean((1, 2)),
            x.std((1, 2)),
            x.max((1, 2)),
            x.min((1, 2)),
            np.abs(z).mean((1, 2)),
            np.abs(z).max((1, 2)),
            radius.ravel()[peak],
            np.log1p(strength),
            ratio,
        ]
    ).astype("f")


def dataset(images, seed=42):
    rng = np.random.default_rng(seed)
    data = []
    for im in images:
        a = patches(im)
        x = a[rng.integers(len(a), size=160), rng.integers(a.shape[1], size=160)]
        data.append(np.stack([describe(x), describe(overlay(x, rng))]))
    return np.concatenate(data, axis=1)


@torch.random.fork_rng(devices=[])
def fit(data, seed):
    torch.manual_seed(seed)
    x = torch.from_numpy(data)
    mean = x.mean((0, 1))
    std = x.std((0, 1)).clamp_min(1e-6)
    x = (x - mean) / std
    net = nn.Sequential(
        nn.Linear(x.shape[-1], 32),
        nn.SiLU(),
        nn.Linear(32, 32),
        nn.SiLU(),
        nn.Linear(32, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(800):
        batch = x[:, torch.randint(x.shape[1], (256,))]
        a, b = net(batch)
        loss = nn.functional.softplus(a).mean() + nn.functional.softplus(-b).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), mean, std


@torch.no_grad()
def fields(im, models):
    a = patches(im)
    x = torch.from_numpy(describe(a.reshape(-1, 48, 48)))
    out = np.stack(
        [net((x - m) / s).numpy().reshape(a.shape[:2]) for net, m, s in models]
    )
    return np.concatenate([out, out.mean(0, keepdims=True)])


def maps(f, reference):
    residual = f - np.maximum(reference, 0)
    return np.stack([cv.blur(x, (n, n)) for x in (f, residual) for n in (1, 3, 5)])


def calibrate(v):
    ref = cv.dilate(np.median(v, axis=0), np.ones((3, 3), "uint8"))
    limits = np.stack([maps(f, ref).max((1, 2)) for f in v]).max(0)
    return ref, limits


def mask(f, shape, margin):
    y, x = np.unravel_index(f.argmax(), f.shape)
    _, labels = cv.connectedComponents((f > 0).astype("uint8"))
    out = np.zeros(shape, "uint8")
    for i, j in zip(*np.where(labels == labels[y, x]), strict=True):
        a, b = i * 10 + 24, j * 10 + 24
        out[a - margin : a + margin, b - margin : b + margin] = 1
    return out > 0


def trace(im, field):
    y, x = np.unravel_index(field.argmax(), field.shape)
    cy, cx = y * 10 + 24, x * 10 + 24
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    z = g - cv.GaussianBlur(g, (0, 0), 1.2)
    a = z[cy - 24 : cy + 24, cx - 24 : cx + 24]
    f = np.abs(rfft2(a * np.outer(np.hanning(48), np.hanning(48)), s=(96, 96)))
    fy, fx = np.fft.fftfreq(96), np.fft.rfftfreq(96)
    r = np.hypot(fy[:, None], fx)
    f[(r < 4 / 48) | (r > 16 / 48)] = 0
    i, j = np.unravel_index(f.argmax(), f.shape)
    yy, xx = np.indices(g.shape)
    phase = 2 * np.pi * (yy * fy[i] + xx * fx[j])

    def smooth(a):
        return cv.GaussianBlur(a.astype("f"), (0, 0), 6)

    amp = np.hypot(smooth(z * np.cos(phase)), smooth(z * np.sin(phase)))
    q = amp / np.sqrt(smooth(z * z) + 1)
    return cy, cx, fy[i], fx[j], q


def outline(im, field, raw):
    y, x = np.unravel_index(field.argmax(), field.shape)
    local = np.full_like(raw, -np.inf)
    area = np.s_[max(y - 2, 0) : y + 3, max(x - 2, 0) : x + 3]
    local[area] = raw[area]
    cy, cx, _, _, q = trace(im, local)
    if q[cy, cx] <= 1e-5:
        return np.zeros_like(q, dtype=bool)
    region = q > q[cy, cx] / 3
    _, labels = cv.connectedComponents(region.astype("uint8"))
    if labels[cy, cx] == 0:
        return np.zeros_like(region)
    return labels == labels[cy, cx]


class Ripple:
    def __init__(self, models, cal):
        self.models = models
        self.cal = cal

    @classmethod
    def learn(cls, train, valid, seeds=(42, 7)):
        d = dataset(train)
        models = [fit(d, s) for s in seeds]
        v = np.stack([fields(im, models) for im in valid])
        return cls(models, [calibrate(a) for a in v.transpose(1, 0, 2, 3)])

    def options(self, im):
        for i, (f, (ref, limits)) in enumerate(
            zip(fields(im, self.models), self.cal, strict=True)
        ):
            scores = maps(f, ref)
            for j, a in enumerate(scores):
                if a.max() > max(limits[j], 0):
                    for margin in (10, 20):
                        yield f"{i}_{j}_{margin}", mask(a, im.shape[:2], margin)
                    yield f"{i}_{j}_trace", outline(im, a, f)

    def refine(self, im, prior):
        if prior.any():
            return prior
        ref, limits = self.cal[-1]
        f = fields(im, self.models)[-1]
        a = maps(f, ref)[-1]
        return outline(im, a, f) if a.max() > max(limits[-1], 0) else prior
