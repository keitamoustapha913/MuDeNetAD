"""Learn to restore intact silhouettes from simulated border losses."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_residue as previous
from .shared_rimloss import Footprint, background


def profiles(im, fp):
    """Measure the first foreground pixel from each edge of the frame."""
    body = (~background(im, fp.center, fp.radius)).astype("B")
    contours = cv.findContours(body, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return [], False
    cnt = max(contours, key=cv.contourArea)
    x, y, w, h = cv.boundingRect(cnt)
    bordered = min(x, y, body.shape[1] - x - w, body.shape[0] - y - h) > 0
    support = cv.drawContours(np.zeros_like(body), [cnt], 0, 1, -1)
    out = []
    for k in range(4):
        a = np.rot90(support, k)
        d = a.argmax(0)
        use = np.flatnonzero(a.any(0))
        idx = use[20:-20]
        z = d[idx].astype("f")
        if len(z) < 201:
            continue

        out.append((k, idx, z))
    return out, bordered and cv.contourArea(cnt) > 0.9 * w * h and len(out) == 4


def edgeinput(z):
    z = np.clip(z, np.median(z) - 60, np.median(z) + 60).astype("f")
    a = np.pad(z, 80, mode="edge")
    return np.stack(
        [
            (z - 0.5 * (a[80 - w : -80 - w] + a[80 + w : len(a) - 80 + w])) / 10
            for w in [3, 12, 25, 50, 80]
        ]
    )


@torch.random.fork_rng(devices=[])
def edgetrain(rows, seed):
    """Regress the depth of synthetic cuts using multiscale deviations."""
    rng = np.random.default_rng(seed)
    xs = []
    ys = []
    for row in rows:
        for k, idx, z in row:
            if len(z) < 201:
                continue
            for j in range(4):
                x = np.arange(len(z)) - rng.integers(50, len(z) - 50)
                width = rng.uniform(8, 100)
                height = rng.uniform(12, 48)
                shape = np.clip(
                    (1 - abs(x / width) ** rng.uniform(0.8, 2)) * rng.uniform(1, 3),
                    0,
                    1,
                )
                delta = height * shape if j else np.zeros_like(shape)
                ids = np.arange(200) + rng.integers(0, len(z) - 199)
                xs.append(edgeinput(z + delta)[:, ids])
                ys.append(delta[ids] / 20)
    x = torch.tensor(np.stack(xs))
    y = torch.tensor(np.stack(ys)).float()
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv1d(5, 16, 5, padding=2),
        nn.SiLU(),
        nn.Conv1d(16, 16, 5, padding=8, dilation=4),
        nn.SiLU(),
        nn.Conv1d(16, 8, 5, padding=24, dilation=12),
        nn.SiLU(),
        nn.Conv1d(8, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.006)
    for _ in range(280):
        i = torch.randint(len(y), (24,))
        loss = (net(x[i])[:, 0] - y[i]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def edgepred(net, row):
    results = []
    for k, idx, z in row:
        r = net(torch.tensor(edgeinput(z))[None]).numpy()[0, 0] * 20
        r[:36] = 0
        r[-36:] = 0
        i = r.argmax()
        results.append((float(r[i]), k, int(idx[i]), r))
    return max(results, key=lambda t: t[0])


def bend(row):
    results = []
    for k, idx, z in row:
        for w in [12, 25, 50, 65, 80]:
            u = np.pad(z, w, mode="edge")
            r = np.convolve(
                z - 0.5 * (u[: -2 * w] + u[2 * w :]), np.ones(7) / 7, "same"
            )
            r[abs(z - np.median(z)) >= 80] = 0
            margin = max(w, 25)
            r[:margin] = 0
            r[-margin:] = 0
            i = r.argmax()
            results.append((float(r[i]), k, i, w))
    return max(results)


def paint(shape, profile, sel, line):
    k, idx, z = profile
    out = np.rot90(np.zeros(shape, bool), k)
    for t in np.flatnonzero(sel):
        out[max(0, round(float(line[t])) - 3) : int(z[t]) + 4, idx[t]] = True
    return np.rot90(out, -k)


def restore(shape, profile, r):
    """Interpolate the intact edge between the shoulders of the predicted cut."""
    _, idx, z = profile
    _, lab = cv.connectedComponents((r > 4).astype("B")[None])
    sel = lab[0] == lab[0, r.argmax()]
    a, b = np.flatnonzero(sel)[[0, -1]]
    l = np.median(z[a - 10 : a])
    h = np.median(z[b + 1 : b + 11])
    line = np.interp(idx, [idx[a], idx[b]], [l, h])
    return paint(shape, profile, sel, line)


def merge(prior, add):
    if prior.any() and (add & prior).sum() < add.sum() * 0.25:
        return prior
    return prior | add


@dataclass
class Border:
    fp: Footprint
    net: nn.Module
    samples: int
    threshold: float
    curve: float

    @classmethod
    def learn(cls, images, valid, seed):
        if not len(images) or not len(valid):
            return None
        fp = Footprint.learn(images, valid)
        if fp is None:
            return None
        rows = [profiles(im, fp) for im in [*images, *valid]]
        if np.mean([ok for _, ok in rows[: len(images)]]) < 0.75:
            return None
        data = [v for v, _ in rows[: len(images)]]
        net = edgetrain(data, seed)
        complete = [v for v, _ in rows if len(v) == 4]
        limit = max(4.0, max(edgepred(net, v)[0] for v in complete))
        curve = np.ceil(max(bend(v)[0] for v in complete))
        return cls(fp, net, sum(map(len, data)), limit, curve)

    def options(self, image, prior):
        result = dict.fromkeys(("prior", "bend", "neural", "complete"), prior)
        row, _ = profiles(image, self.fp)
        if len(row) != 4:
            return result
        score, k, i, w = bend(row)
        if score > self.curve:
            _, idx, z = row[k]
            line = np.interp(idx, [idx[i - w], idx[i + w]], [z[i - w], z[i + w]])
            sel = (abs(idx - idx[i]) < w) & (z - line > 2)
            result["bend"] = merge(prior, paint(prior.shape, row[k], sel, line))
        level, side, _, r = edgepred(self.net, row)
        if level > self.threshold:
            result["neural"] = merge(prior, restore(prior.shape, row[side], r))
            if score > self.curve and k == side:
                result["complete"] = result["neural"]
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    border: Border | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            previous.Inspector.learn(sources, images, valid, seed),
            Border.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.border is None
            else self.border.options(image, prior)["complete"]
        )
