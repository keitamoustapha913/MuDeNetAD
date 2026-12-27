"""Estimate a moving material boundary from normal appearance regions."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .data import pose, translate
from .mode_tracks import detail, locate


def geometry(template, outer):
    y, x = np.nonzero(outer)
    if not len(y):
        return None
    axis = int(np.ptp(x) > np.ptp(y))
    body = (template > 0.5).T if axis else template > 0.5
    region = outer.T if axis else outer
    rows = np.flatnonzero(body.any(1))
    occupied = np.flatnonzero(region.any(1))
    if not len(rows):
        return None
    reverse = rows[-1] - occupied[-1] > occupied[0] - rows[0]
    if reverse:
        body, region = body[::-1], region[::-1]
    # Complete the silhouette across internal gaps and dark rims.
    a = body.argmax(1)
    b = body.shape[1] - body[:, ::-1].argmax(1)
    col = np.arange(body.shape[1])
    full = body.any(1)[:, None] & (col >= a[:, None]) & (col < b[:, None])
    start = int(np.flatnonzero(region.any(1))[0])
    if start - np.flatnonzero(full.any(1))[0] < len(full) * 0.05:
        return None
    return axis, bool(reverse), full, start


def fit(colors, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.tensor(np.stack(colors), dtype=torch.float32) / 127.5 - 1
        net = nn.Sequential(
            nn.Linear(3, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(500):
            y = torch.randint(2, (512,))
            sample = x[y, torch.randint(x.size(1), y.shape)]
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(sample)[:, 0], y.float()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def boundary(scores, valid):
    # Minimum cost split into an exterior prefix and a material suffix.
    weight = np.where(valid, scores, 0).sum(1) / np.maximum(1, valid.sum(1))
    return int(np.argmin(np.r_[0, weight.cumsum()]))


class Layer:
    def orient(self, z):
        if self.axis:
            z = z.swapaxes(0, 1)
        return z[::-1] if self.reverse else z

    @classmethod
    def learn(cls, tracks, aligned, val, seed):
        if not tracks or not tracks.parts:
            return None
        info = geometry(tracks.template, tracks.outer)
        if info is None:
            return None
        self = cls()
        self.tracks = tracks
        self.axis, self.reverse, self.full, self.start = info
        self.index = np.arange(len(self.full))[:, None]
        self.inner = cv.erode(self.full.astype("uint8"), np.ones((9, 9), "uint8")) > 0
        exterior = self.inner & (self.index < self.start)
        material = self.inner & self.orient(tracks.outer)
        rng = np.random.default_rng(seed)
        samples = []
        for mask in [exterior, material]:
            if not mask.any():
                return None
            y, x = np.nonzero(mask)
            k = rng.integers(len(y), size=(len(aligned), 256))
            samples.append(
                np.concatenate(
                    [
                        self.orient(im)[y[j], x[j]]
                        for im, j in zip(aligned, k, strict=True)
                    ]
                )
            )
        self.net = fit(samples, seed)
        levels = [
            self.measure(translate(im, pose(im, tracks.template)))[0] for im in val
        ]
        levels.extend(self.measure(im)[0] for im in aligned)
        self.center = int(np.median(levels))
        self.limit = int(max(abs(np.array(levels) - self.center)))
        if (
            abs(self.center - self.start) > len(self.full) * 0.05
            or self.limit > len(self.full) * 0.05
        ):
            return None
        return self

    @torch.no_grad()
    def measure(self, z):
        view = detail(z)
        labels = np.zeros(view.shape, bool)
        for p in self.tracks.parts:
            x, y, _ = locate(view, p.ref, p.box)
            x, y = int(x), int(y)
            w, h = p.dims
            labels[y : y + h, x : x + w] = True
        visible = self.full & ~self.orient(labels)
        valid = visible & self.inner
        scores = np.zeros(valid.shape, "f")
        pixels = torch.tensor(self.orient(z)[valid], dtype=torch.float32)
        scores[valid] = self.net(pixels / 127.5 - 1)[:, 0].sigmoid().numpy() - 0.5
        return boundary(scores, valid), visible

    def options(self, im):
        shift = pose(im, self.tracks.template)
        level, visible = self.measure(translate(im, shift))
        normal = self.index >= self.center
        masks = {"surface": visible & normal}
        if abs(level - self.center) > self.limit * 1.5:
            masks["change"] = visible & (normal ^ (self.index >= level))
        out = {}
        for name, mask in masks.items():
            if self.reverse:
                mask = mask[::-1]
            if self.axis:
                mask = mask.T
            out[name] = translate(mask.astype("uint8"), tuple(-v for v in shift)) > 0
        return out


class LayerInspector:
    """Preserve missing or displaced patch warnings before refining extent."""

    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, prior, tracks, aligned, val, seed):
        return cls(prior, Layer.learn(tracks, aligned, val, seed))

    def predict(self, im):
        if self.model is not None:
            mask = self.model.options(im).get("change")
            if mask is not None and "clear" not in self.model.tracks.options(im):
                return mask
        return self.prior.predict(im)
