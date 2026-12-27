"""Estimate colour novelty and unexpected background from good photographs."""

import cv2 as cv
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch import nn

from .motif_space import gray
from .remnant import largest


def code(im):
    return tuple(cv.split(cv.blur(im, (3, 3)) // 4))


def table(hist, seed):
    """Distinguish observed colours from channel perturbations and random colours."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.tensor(np.argwhere(hist > 0), dtype=torch.float32) / 63
        w = torch.tensor(hist[hist > 0] ** 0.55)
        ids = torch.multinomial(w, 800 * 512, replacement=True).reshape(800, 512)
        net = nn.Sequential(
            nn.Linear(3, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.005)
        y = torch.arange(1024) >= 512

        def features(x):
            b, g, r = x.unbind(1)
            return torch.stack((g * 3 - 1.5, (b - g) * 12, (r - g) * 12), 1)

        for ix in ids:
            good = x[ix]
            bad = torch.cat(
                [
                    (good[:384] + torch.randn(384, 3) * 0.10).clamp(0, 1),
                    torch.rand(128, 3),
                ]
            )
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(features(torch.cat([good, bad]))).flatten(), y.float()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            query = (
                torch.tensor(
                    np.indices(hist.shape).reshape(3, -1).T, dtype=torch.float32
                )
                / 63
            )
            return net(features(query)).numpy().reshape(hist.shape)


class Support:
    def __init__(self, train, val, seeds=(42, 7)):
        hist = np.zeros((64,) * 3, np.int64)
        edge = []
        for im in train:
            b, g, r = code(im)
            hist += np.bincount(
                (b.astype("i") * 4096 + g.astype("i") * 64 + r).ravel(),
                minlength=hist.size,
            ).reshape(hist.shape)
            q = gray(im)
            edge.append(
                np.concatenate(
                    [q[:6].ravel(), q[-6:].ravel(), q[:, :6].ravel(), q[:, -6:].ravel()]
                )[::10]
            )
        self.hist = hist
        self.level = np.percentile(edge, 99.9)
        count = sum((gray(im) < self.level).astype("i") for im in train)
        self.inside = count < len(train) * 0.02
        self.dist = distance_transform_edt(hist == 0)
        self.tables = {str(s): table(hist, s) for s in seeds}
        if not len(val):
            raise ValueError("Need good validation photos")
        self.limits = {key: 0 for key in ("gap", "color", *self.tables)}
        for im in val:
            for k, v in self.options(im).items():
                self.limits[k] = max(self.limits[k], int(v.sum()))

    def predict(self, im, prior, seed):
        seed = str(seed)
        if seed not in self.tables:
            raise ValueError("Seed was not trained")
        opts = self.options(im)
        sizes = {k: int(v.sum()) for k, v in opts.items()}
        selected = choose(self.limits, sizes, int(prior.sum()), seed)
        if selected is None:
            return prior
        key, i = selected
        return expand(opts[key], i)

    def options(self, im):
        idx = code(im)

        def clean(x, k=7):
            return cv.morphologyEx(
                np.uint8(x), cv.MORPH_CLOSE, np.ones((k, k), "uint8")
            )

        m = clean(self.inside & (gray(im) < self.level))
        gap = largest(cv.morphologyEx(m, cv.MORPH_OPEN, np.ones((5, 5), "uint8")) > 0)
        out = {"gap": gap, "color": largest(clean(self.dist[idx] > 1.5) > 0)}
        for seed, t in self.tables.items():
            out[seed] = largest(clean(t[idx] > 2) > 0)
        return out


def choose(limits, sizes, prior, seed, mode="full"):
    c = sizes.get("color", 0) if mode in ("full", "color", "joint") else 0
    n = sizes.get(seed, 0) if mode in ("full", "network", "joint") else 0
    gap = sizes.get("gap", 0) if mode in ("full", "gap") else 0
    color = c > max(25, 2 * limits["color"])
    learned = n > max(16, limits[seed] * (1 if color else 2.2))
    if prior and not (color and learned and c > 1000 and c > 0.8 * n and prior > 3 * n):
        return None
    if color or learned:
        if color and (not learned or c >= 0.85 * n):
            return "color", 0 if c < 350 else 1
        return seed, 1
    if gap > max(50, 1.6 * limits["gap"]):
        return "gap", 2
    return None


def expand(mask, index):
    width = (1, 5, 13)[index]
    return cv.dilate(np.uint8(mask), np.ones((width, width), "uint8")) > 0
