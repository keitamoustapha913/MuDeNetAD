"""Learn whether the appearance at two scales belongs with the wider surface."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .blemish import region


def features(im, mask):
    x, y, w, h = cv.boundingRect(mask.astype("B"))
    color = cv.copyMakeBorder(im, 24, 24, 24, 24, cv.BORDER_REFLECT)[
        y : y + h + 48, x : x + w + 48
    ].astype("f")
    gray = cv.cvtColor(color, cv.COLOR_BGR2GRAY)
    fine = cv.absdiff(gray, cv.blur(gray, (5, 5)))
    gx, gy = [cv.Sobel(gray, cv.CV_32F, i, 1 - i) for i in [0, 1]]
    mag = cv.magnitude(gx, gy)

    def avg(v, k):
        return cv.blur(v, (k, k))[::4, ::4]

    out = []
    for k in [7, 21, 49]:
        mu = avg(color, k)
        sd = np.sqrt(np.maximum(0, avg(color**2, k) - mu**2))
        edge = avg(mag, k)
        coherence = np.hypot(avg(gx, k), avg(gy, k)) / (edge + 1)
        out.extend([mu, sd, avg(fine, k), coherence])
    return np.dstack(out)[6:-6, 6:-6]


def train_net(train, seed, channels):
    torch.manual_seed(seed)
    rows = torch.from_numpy(train)
    mean, sd = rows.mean(0), rows.std(0).clamp_min(0.01)
    rows = (rows - mean) / sd
    d = rows.size(1)
    net = nn.Sequential(
        nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(1500):
        a = rows[torch.randint(len(rows), (512,))]
        b = a.clone()
        b[:, :channels] = a[torch.randperm(len(a)), :channels]
        v = net(torch.cat([a, b])).flatten()
        loss = (
            nn.functional.softplus(v[:512]).mean()
            + nn.functional.softplus(-v[512:]).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net, mean, sd


@torch.no_grad()
def response(model, x):
    net, mu, sd = model
    return net((torch.from_numpy(x) - mu) / sd)[:, :, 0].numpy()


def examples(train, mask):
    x, y, w, h = cv.boundingRect(mask.astype("B"))
    sub = mask[y : y + h : 4, x : x + w : 4].astype(bool)
    rng = np.random.default_rng(42)
    rows = np.concatenate(
        [features(im, mask)[sub][rng.integers(sub.sum(), size=512)] for im in train]
    )
    return rows, sub


def fit(rows, seeds, channels):
    with torch.random.fork_rng(devices=[]):
        return [train_net(rows, s, channels) for s in seeds]


def field(nets, ft):
    return np.mean([response(net, ft) for net in nets], 0)


def proposals(f, sub):
    _, labels = cv.connectedComponents(np.uint8((f > 0) & sub))
    if not labels.any():
        return []
    mass = np.bincount(labels.ravel(), weights=f.ravel())
    mass[0] = 0
    out = []
    for signal in [f, cv.blur(f, (3, 3))]:
        peak = np.where(labels > 0, signal, -np.inf)
        i, j = np.unravel_index(peak.argmax(), peak.shape)
        out.append((float(max(0, peak[i, j])), labels == labels[i, j]))
    out.append((float(mass.max()), labels == mass.argmax()))
    return out


def project(mask, component, pad):
    x, y, _w, _h = cv.boundingRect(mask.astype("B"))
    m = cv.warpAffine(
        component.astype("B"),
        np.float32([[4, 0, x], [0, 4, y]]),
        mask.shape[::-1],
        flags=cv.INTER_LINEAR,
    )
    d = 2 * pad + 1
    return cv.dilate(m, cv.getStructuringElement(cv.MORPH_ELLIPSE, (d, d))).astype(bool)


def limits(cal):
    a = np.asarray(cal)
    if (
        a.ndim != 2
        or a.shape[1] != 3
        or not len(a)
        or not np.isfinite(a).all()
        or a.min() < 0
    ):
        raise ValueError("Invalid normal calibration")
    return a.max(0)


def select(values, cut, mode="peak", factor=1.5):
    j = ("peak", "average", "mass").index(mode)
    return j if values[j] > factor * cut[j] else None


class Context:
    @classmethod
    def learn(cls, train, val, seeds):
        mask = region(train)
        if mask is None:
            return None
        self = cls()
        self.mask = mask
        rows, self.sub = examples(train, mask)
        self.nets = fit(rows, seeds, 16)
        self.cut = limits([[v for v, _ in self.options(im)] or [0] * 3 for im in val])
        return self

    def options(self, im):
        return proposals(field(self.nets, features(im, self.mask)), self.sub)

    def predict(self, im, prior):
        if prior.any():
            return prior
        opts = self.options(im)
        if not opts:
            return prior
        j = select([v for v, _ in opts], self.cut)
        return prior if j is None else project(self.mask, opts[j][1], 4)
