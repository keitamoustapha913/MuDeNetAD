"""Learn whether a reflection is unusual from a two-dimensional view of its surroundings."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .luster import peaks, regions, sums


def patches(im, points, normal):
    tangent = normal[:, ::-1] * [1, -1]
    across = np.arange(-6, 7)
    along = np.arange(-8, 9, 2)
    offsets = (
        normal[:, None, None] * across[None, None, :, None]
        + tangent[:, None, None] * along[None, :, None, None]
    )
    y, x = (points[:, None, None] + np.rint(offsets).astype(int)).transpose(3, 0, 1, 2)
    a = cv.blur(im, (3, 3))
    return a[y.clip(0, len(im) - 1), x.clip(0, im.shape[1] - 1)]


def encode(a):
    x = a.astype("f")
    gray = x.mean(3)
    residual = gray - gray.mean(2, keepdims=True)
    colors = x.mean((1, 2))
    return np.concatenate(
        [(colors - 128) / 64, x.std((1, 2)) / 32, residual.reshape(len(a), 117) / 24], 1
    )


def insert(x, rng):
    n = len(x)
    along = np.arange(-8, 9, 2)[None, :, None]
    across = np.arange(-6, 7)[None, None]
    shift = rng.uniform(-0.7, 0.7, (n, 1, 1)) + along * rng.uniform(
        -0.38, 0.38, (n, 1, 1)
    )
    shift += along**2 * rng.uniform(-0.02, 0.02, (n, 1, 1))
    width = rng.uniform(1, 2.7, (n, 1, 1))
    light = np.exp(-0.5 * ((across - shift) / width) ** 2)
    gain = rng.uniform(10, 65, (n, 1, 1, 1)) + rng.normal(0, 3, (n, 1, 1, 3))
    return np.uint8(np.clip(x + gain * light[..., None], 0, 255))


def examples(train, seed):
    rng = np.random.default_rng(seed)
    clean = []
    altered = []
    dirs = np.array([[4, 0], [0, 4], [3, 3], [3, -3]]) / 4
    for im in train:
        pts, v = peaks(im)
        if len(pts):
            sel = rng.integers(len(pts), size=384)
            clean.append(encode(patches(im, pts[sel], v[sel])))
        loc = rng.integers([11, 11], np.array(im.shape[:2]) - 11, (192, 2))
        raw = patches(im, loc, dirs[rng.integers(4, size=len(loc))])
        altered.append(encode(insert(raw, rng)))
    if not clean:
        return None
    return tuple(torch.from_numpy(np.concatenate(a)) for a in (clean, altered))


def fit(data, seed):
    normal, edits = data
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(normal.shape[1], 64),
            nn.SiLU(),
            nn.Linear(64, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        for _ in range(1200):
            x = torch.cat(
                [
                    normal[torch.randint(len(normal), (512,))],
                    edits[torch.randint(len(edits), (128,))],
                ]
            )
            z = net(x).flatten()
            loss = (
                nn.functional.softplus(z[:512]).topk(128).values.mean()
                + nn.functional.softplus(-z[512:]).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def response(im, nets):
    pts, v = peaks(im)
    f = torch.from_numpy(encode(patches(im, pts, v)))
    z = np.stack([m(f).numpy().ravel() for m in nets])
    out = np.zeros((len(nets), *im.shape[:2]), "f")
    out[:, pts[:, 0], pts[:, 1]] = z.clip(0)
    return out


def fields(im, nets):
    a = response(im, nets)
    return {"first": a[0], "second": a[1], "average": a.mean(0), "shared": a.min(0)}


class Glint:
    def __init__(self, nets, val):
        self.nets = nets
        self.limits = {}
        for im in val:
            for name, a in fields(im, nets).items():
                self.limits[name] = max(
                    float(sums(a).max()), self.limits.get(name, 0.0)
                )

    @classmethod
    def learn(cls, train, val, seeds=(42, 7)):
        if len(seeds) != 2 or seeds[0] == seeds[1]:
            raise ValueError("Two distinct starts are required")
        nets = []
        for seed in seeds:
            data = examples(train, seed)
            if data is None:
                return None
            nets.append(fit(data, seed))
        return cls(nets, val)

    def masks(self, im):
        out = {}
        for name, a in fields(im, self.nets).items():
            if sums(a).max() > self.limits[name]:
                opts = regions(im, a)
                out[name] = opts["body"]
                if "soft" in opts:
                    out[name + "_soft"] = opts["soft"]
        return out
