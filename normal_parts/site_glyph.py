"""Discover recurrent high-contrast detail and localize missing strokes."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def glyph_feature(im):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    return cv.morphologyEx(g, cv.MORPH_BLACKHAT, np.ones((9, 9), "uint8"))


def glyph_peak(im):
    f = glyph_feature(im)
    s = cv.boxFilter(f.astype("f") ** 2, -1, (51, 51))
    _, v, _, (x, y) = cv.minMaxLoc(s)
    return x, y, v**0.5


def glyph_base(ims):
    spots = np.array([glyph_peak(im) for im in ims])
    i = np.argmin(np.linalg.norm(spots[:, :2] - np.median(spots[:, :2], 0), axis=1))
    m = np.int32(spots[i, :2])
    f = glyph_feature(ims[i])
    a = cv.getRectSubPix(f, (121, 121), tuple(m.astype(float)))
    y, x = np.mgrid[-60:61, -60:61]
    active = np.where(a > np.percentile(a, 97), a, 0)
    if not active.any():
        return None
    mid = np.array([(z * active).sum() / active.sum() for z in [x, y]])

    return np.rint(m + mid).astype(int), f


def glyph_loc(f, k, xy):
    h, w = k.shape
    crop = cv.getRectSubPix(f, (w + 128, h + 128), tuple(xy.astype(float)))
    _, s, _, (u, v) = cv.minMaxLoc(cv.matchTemplate(crop, k, cv.TM_CCOEFF_NORMED))
    M = np.eye(2, 3, dtype="f")
    try:
        _, aff = cv.findTransformECC(
            k, crop[v : v + h, u : u + w], M.copy(), cv.MOTION_EUCLIDEAN, (3, 20, 1e-4)
        )
        if np.linalg.norm(aff[:, 2]) < 12:
            M = aff
    except cv.error:
        pass
    M[:, 2] += xy + np.array([u - 64, v - 64]) - [w // 2, h // 2]
    z = cv.warpAffine(f, M, (w, h), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)
    return s, z, M


def glyph_fit(ims):
    item = glyph_base(ims)
    if item is None:
        return None
    m, f = item
    a = cv.getRectSubPix(f, (121, 121), tuple(m.astype(float)))
    y, x = np.mgrid[-60:61, -60:61]
    active = a > np.percentile(a, 97)
    if not active.any():
        return None
    lo = np.array([np.percentile(z[active], 1) for z in (x, y)])
    hi = np.array([np.percentile(z[active], 99) for z in (x, y)])

    xy = m + np.rint((lo + hi) / 2).astype(int)
    size = (np.rint((hi - lo) / 2).astype(int) + 5) * 2 + 1
    if (xy - size // 2 < 0).any() or (xy + size // 2 >= f.shape[::-1]).any():
        return None
    k = cv.getRectSubPix(f, tuple(size), tuple(xy.astype(float)))
    feats = [glyph_feature(im) for im in ims]
    for _ in range(2):
        rows = [glyph_loc(f, k, xy) for f in feats]

        k = np.uint8(np.median(np.stack([z for s, z, M in rows]), 0))
    return k, xy


def inputs(kernel, seen):
    k = kernel.astype("f")
    z = seen.astype("f")
    peak = cv.dilate(z, np.ones((3, 3), "uint8"))
    d = (k - peak).clip(0)
    return np.dstack([k, z, peak, d, *[cv.blur(d, (w, w)) for w in (3, 7, 13)]]) / 128


@dataclass
class Reference:
    kernel: np.ndarray
    xy: np.ndarray
    healthy: np.ndarray
    cutoff: float

    @classmethod
    def learn(cls, train, val):
        item = glyph_fit(train[::6])
        if item is None:
            return None
        k, xy = item
        rows = [
            glyph_loc(glyph_feature(im), k, xy) for ims in (train, val) for im in ims
        ]
        scores = np.array([v[0] for v in rows])
        if np.median(scores) < 0.7 or scores.min() < 0.45:
            return None
        return cls(k, xy, np.stack([z for _, z, _ in rows]), float(scores.min() * 0.75))

    def examples(self, seed):
        rng = np.random.default_rng(seed)
        k = self.kernel
        y, x = np.indices(k.shape)
        threshold = cv.threshold(k, 0, 255, cv.THRESH_OTSU)[0] * 0.5
        a, b = [], []
        for z in self.healthy[::3]:
            # Remove a contiguous patch of fine detail and retain real background variation.
            i, j = rng.choice(np.argwhere(k > threshold))
            r = rng.integers(4, 22)
            mask = (abs(y - i) <= r) & (abs(x - j) <= r)
            changed = np.where(mask, np.uint8(rng.integers(0, 12)), z)
            positive = (k > threshold) & mask
            a.append(inputs(k, changed)[positive])
            b.append(inputs(k, z).reshape(-1, 7)[::3])
        return np.vstack(a), np.vstack(b)


def learn(examples, seed):
    pos, neg = [
        torch.from_numpy(np.concatenate(group)) for group in zip(*examples, strict=True)
    ]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(7, 24), nn.SiLU(), nn.Linear(24, 12), nn.SiLU(), nn.Linear(12, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.006)
        for _ in range(500):
            a = pos[torch.randint(len(pos), (128,))]
            b = neg[torch.randint(len(neg), (384,))]
            out = net(torch.cat([a, b])).flatten()
            loss = (
                nn.functional.softplus(-out[:128]).mean()
                + nn.functional.softplus(out[128:]).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def response(x, net):
    if net is None:
        return x[:, :, 3]
    return net(torch.from_numpy(x))[:, :, 0].sigmoid().numpy()


def score(field):
    return float(cv.blur(field, (7, 7)).max())


@dataclass
class Inspector:
    ref: Reference
    models: dict
    limits: dict

    @classmethod
    def calibrate(cls, ref, models):
        limits = {key: 0.0 for key in models}
        for z in ref.healthy:
            x = inputs(ref.kernel, z)
            for key, net in models.items():
                limits[key] = max(limits[key], score(response(x, net)))
        return cls(ref, models, limits)

    def options(self, im):
        s, z, matrix = glyph_loc(glyph_feature(im), self.ref.kernel, self.ref.xy)
        if s < self.ref.cutoff:
            return {}
        x = inputs(self.ref.kernel, z)
        out = {}
        for key, net in self.models.items():
            field = response(x, net)
            confidence = score(field)
            if confidence <= self.limits[key]:
                continue
            cut = (
                0.5
                if net is not None
                else cv.threshold(self.ref.kernel, 0, 255, cv.THRESH_OTSU)[0] / 256
            )
            mask = cv.warpAffine(np.float32(field > cut), matrix, im.shape[1::-1]) > 0.5
            if mask.any():
                if net is not None:
                    out["uncapped" + key] = mask
                if net is None or confidence > 0.5:
                    out[key] = mask
        return out

    def refine(self, im, prior, seed):
        return prior if prior.any() else self.options(im).get(str(seed), prior)
