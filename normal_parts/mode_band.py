"""Predict local appearance groups along a learned material region."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .layer_extent import geometry
from .mode_tracks import detail, locate


def fit(x, y, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.tensor(x, dtype=torch.float32)
        y = torch.tensor(y, dtype=torch.long)
        net = nn.Sequential(
            nn.Linear(5, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.SiLU(),
            nn.Linear(32, len(y.unique())),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.006)
        for _ in range(600):
            idx = torch.randint(len(y), (512,))
            loss = nn.functional.cross_entropy(net(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


class Band:
    @classmethod
    def learn(cls, tracks, train, labels, seed):
        geo = geometry(tracks.template, tracks.outer)
        if geo is None:
            return None
        self = cls()
        self.parts = tracks.parts
        self.axis, self.reverse, full, self.start = geo
        self.cover = full & (np.arange(len(full))[:, None] >= self.start)
        self.inside = (
            cv.erode(
                self.orient(tracks.outer).astype("uint8"), np.ones((9, 9), "uint8")
            )
            > 0
        )
        if not self.inside.any():
            return None
        self.coord = (
            np.indices(full.shape).transpose(1, 2, 0).astype("f")
            / np.array(full.shape, dtype="f")
            * 2
            - 1
        )
        samples = []
        rng = np.random.default_rng(seed)
        for z in train:
            valid = self.valid(z)
            y, x = np.nonzero(valid & self.inside)
            if not len(y):
                return None
            j = rng.integers(len(y), size=384)
            samples.append(self.features(z, y[j], x[j]))
        self.net = fit(np.vstack(samples), np.repeat(labels, 384), seed)
        return self

    def orient(self, z):
        if self.axis:
            z = z.swapaxes(0, 1)
        return z[::-1] if self.reverse else z

    def valid(self, z):
        mask = np.ones(z.shape[:2], bool)
        v = detail(z)
        for p in self.parts:
            x, y, _ = locate(v, p.ref, p.box)
            x, y = int(x), int(y)
            w, h = p.dims
            mask[y : y + h, x : x + w] = False
        return self.orient(mask)

    def features(self, z, y, x):
        rgb = self.orient(cv.blur(z, (7, 7)))[y, x].astype("f") / 127.5 - 1
        return np.hstack([rgb, self.coord[y, x]])

    @torch.no_grad()
    def options(self, z, k):
        valid = self.valid(z)
        y, x = np.nonzero(valid & self.inside)
        scores = self.net(torch.tensor(self.features(z, y, x))).softmax(1).numpy()[:, k]
        count = np.bincount(y, minlength=len(valid))
        mass = np.bincount(y, weights=1 - scores, minlength=len(valid))
        ratio = mass / np.maximum(count, 1)
        rows = np.flatnonzero(count > 0)
        if not len(rows):
            return {}
        out = {}
        for cut in (0.5, 0.7):
            high = ratio[rows] > cut
            if high.mean() < 0.05:
                continue
            end = rows[-1] + 1
            if high.mean() > 0.8:
                end = len(valid)
            idx = np.argmax(np.r_[0, np.cumsum(high * 2 - 1)])
            if idx < 0.05 * len(rows):
                continue
            stop = rows[idx] if idx < len(rows) else end
            if high.mean() > 0.8:
                stop = end
            mask = self.cover & valid & (np.arange(len(valid))[:, None] < stop)
            if self.reverse:
                mask = mask[::-1]
            if self.axis:
                mask = mask.T
            out[f"band_{cut}"] = mask
        return out
