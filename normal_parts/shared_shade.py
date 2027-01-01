"""Learn local shade changes from healthy color distributions and simulated tints."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch import nn

from . import shared_border as previous


def bins(im):
    """Quantize local brightness and two opponent color differences."""
    b, g, r = cv.split(cv.blur(im, (7, 7)).astype("f"))
    l = (b + g + r) / 3
    return (
        (l / 4).astype("i") * 128**2
        + np.clip(np.rint(g - 0.5 * (b + r) + 64), 0, 127).astype("i") * 128
        + np.clip(np.rint(b - r + 64), 0, 127).astype("i")
    )


def reference(ims):
    cnt = sum(np.bincount(bins(im).ravel(), minlength=64 * 128**2) for im in ims)
    return distance_transform_edt(cnt.reshape(64, 128, 128) < 3).astype("f").ravel()


def groups(im, ref):
    a = ref[bins(im)]
    _, lab, stat, _ = cv.connectedComponentsWithStats(
        cv.dilate((a > 0).astype("B"), np.ones((9, 9), "B"))
    )
    rows = []
    for k in np.flatnonzero(stat[1:, 4] > 200) + 1:
        x, y, w, h, _ = stat[k]
        u = np.s_[y : y + h, x : x + w]
        yy, xx = np.where((lab[u] == k) & (a[u] > 0))
        v = a[yy + y, xx + x]
        rows.append((len(xx), v.sum(), np.c_[xx + x, yy + y]))
    return sorted(rows, reverse=True, key=lambda v: v[0])


def features(z, im):
    n, s, xy = z
    x, y = xy.T
    b, g, r = im[y, x].astype("f").T
    y0 = (b + g + r) / 3
    # Use both spatial spread and color variation to characterize the group.
    span = np.sqrt(np.maximum(0, np.linalg.eigvalsh(np.cov(xy.T))))
    density = n / (1 + np.prod(span) * 12)
    c = np.stack([g - (b + r) * 0.5, b - r], 1)
    norms = np.linalg.norm(c, axis=1)
    dif = np.linalg.norm(c - c.mean(0), axis=1)
    return np.array(
        [
            np.log1p(n / 100),
            np.log1p(s / n),
            np.log1p(s / 500),
            density,
            span[0] / 10,
            span[1] / 30,
            y0.mean() / 128 - 1,
            y0.std() / 35,
            norms.mean() / 25,
            dif.mean() / 10,
        ],
        dtype="f",
    )


def tint(im, rng):
    h, w = im.shape[:2]
    x, y = rng.integers([60, 60], [w - 60, h - 60])
    a, b = rng.integers([6, 8], [23, 42])
    alpha = np.zeros((h, w), "B")
    cv.ellipse(
        alpha,
        (int(x), int(y)),
        (int(a), int(b)),
        float(rng.uniform(0, 180)),
        0,
        360,
        1,
        -1,
    )
    change = rng.normal(size=3)
    change = change / np.linalg.norm(change) * rng.uniform(10, 55)
    return np.clip(im + alpha[..., None] * change, 0, 255).astype("B"), alpha


def samples(ims, seed):
    """Fit a palette on one half and sample intact and tinted regions on the other."""
    ref = reference(ims[: len(ims) // 2])
    rng = np.random.default_rng(seed)
    xs = []
    ys = []
    for im in ims[len(ims) // 2 :]:
        for z in groups(im, ref):
            if z[0] >= 50:
                xs.append(features(z, im))
                ys.append(0)
        for _ in range(4):
            edited, mask = tint(im, rng)
            for z in groups(edited, ref):
                if z[0] < 50:
                    continue
                x, y = z[2].T
                if mask[y, x].mean() > 0.65:
                    xs.append(features(z, edited))
                    ys.append(1)
    if len(set(ys)) != 2:
        return None
    return torch.tensor(np.stack(xs)), torch.tensor(ys).float()


@torch.random.fork_rng(devices=[])
def train(data, seed):
    torch.manual_seed(seed)
    x, y = data
    net = nn.Sequential(nn.Linear(x.shape[1], 16), nn.SiLU(), nn.Linear(16, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(120):
        loss = nn.functional.binary_cross_entropy_with_logits(net(x)[:, 0], y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def extend(prior, group):
    n, strength, xy = group
    x, y = xy.T
    sel = np.zeros(prior.shape, "B")
    sel[y, x] = 1
    sel = cv.morphologyEx(
        sel, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))
    )
    if not prior.any() and strength < 4 * n:
        sel = cv.dilate(sel, np.ones((5, 5), "B"))
    if prior.any() and (prior & sel).sum() < 0.25 * min(prior.sum(), sel.sum()):
        return prior
    return prior | (sel > 0)


@dataclass
class Shade:
    ref: np.ndarray
    depth: np.ndarray
    width: int
    net: nn.Module
    samples: int
    limits: np.ndarray

    @classmethod
    def learn(cls, residue, images, valid, seed):
        if (
            residue is None
            or len(images) < 2
            or not len(valid)
            or min(residue.depth.shape) <= 120
        ):
            return None
        data = samples(images, seed)
        if data is None:
            return None
        result = cls(
            reference(images),
            residue.depth,
            residue.model.width,
            train(data, seed),
            len(data[1]),
            np.zeros(2),
        )
        for im in [*images, *valid]:
            for i, (score, _) in enumerate(result.rank(im)):
                result.limits[i] = max(result.limits[i], score)
        return result

    @torch.no_grad()
    def rank(self, im):
        raw = neural = (0.0, None)
        for z in groups(im, self.ref):
            n, strength, xy = z
            x, y = xy.T
            if np.median(self.depth[y, x]) <= self.width:
                continue
            if strength > raw[0]:
                raw = (strength, z)
            if n < 50:
                continue
            p = float(self.net(torch.tensor(features(z, im))).sigmoid()[0])
            score = p * float(strength)
            if score > neural[0]:
                neural = (score, z)
        return raw, neural

    def options(self, image, prior):
        """Prefer the neural candidate and fall back to excess color distance."""
        result = dict.fromkeys(("prior", "raw", "neural", "complete"), prior)
        for key, (strength, group), limit in zip(
            ("raw", "neural"), self.rank(image), self.limits, strict=True
        ):
            if strength > limit:
                result[key] = extend(prior, group)
                result["complete"] = result[key]
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    shade: Shade | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        return cls(base, Shade.learn(base.base.residue, images, valid, seed))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.shade is None
            else self.shade.options(image, prior)["complete"]
        )
