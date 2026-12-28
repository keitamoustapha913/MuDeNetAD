"""Predict healthy material occupancy from component offsets and image position."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_excess import candidate, landmarks, material, replace


def inputs(p, shape, r, step=5):
    h, w = shape
    y, x = np.mgrid[:h:step, :w:step].astype("f")
    xy = np.stack((x, y), -1)
    delta = (xy[..., None, :] - np.float32(p[:-1, :2])) / r
    ids = np.square(delta).sum(-1).argmin(-1)
    z = np.take_along_axis(delta, ids[..., None, None], axis=2).squeeze(2)
    return np.concatenate([z, xy / max(h, w)], -1)


def train_net(rows, mask, r, seed):
    torch.manual_seed(seed)
    sel = mask[::5, ::5]
    xx = []
    yy = []
    for a, p in rows:
        xx.append(inputs(p, mask.shape, r)[sel])
        yy.append(a[::5, ::5][sel])
    x = torch.from_numpy(np.concatenate(xx))
    y = torch.from_numpy(np.concatenate(yy).astype("f"))
    net = nn.Sequential(
        nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for i in range(1200):
        ids = torch.randint(len(y), (2048,))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x[ids]).flatten(), y[ids]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def energy(net, p, shape, r):
    x = torch.from_numpy(inputs(p, shape, r))
    e = -net(x).squeeze(-1).numpy()
    y, x = np.mgrid[: shape[0], : shape[1]].astype("f") / 5
    return cv.remap(e, x, y, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)


@dataclass
class Occupancy:
    detector: object
    mask: np.ndarray
    level: float
    limit: float
    r: int
    net: nn.Module
    cuts: dict
    maxima: dict

    @classmethod
    def learn(cls, train, val, seed):
        setup = landmarks(train, val, seed)
        if setup is None:
            return None
        detector, mask, level, limit, r, t, v = setup

        def rows(images, points):
            for im, p in zip(images, points, strict=True):
                a = material(im, p, mask, level, limit)
                if a is not None and a.any():
                    yield a, p

        examples = list(rows(train, t))
        if not examples:
            return None
        net = train_net(examples, mask, r, seed)

        def scores(group):
            for a, p in group:
                yield a, energy(net, p, mask.shape, r)

        spans = [np.percentile(e[a], [98, 99]) for a, e in scores(examples)]
        cuts = dict(zip(("wide", "learned"), np.median(spans, axis=0), strict=True))
        maxima = dict.fromkeys(cuts, 0)
        for group in (examples, rows(val, v)):
            for row in scores(group):
                for tag, cut in cuts.items():
                    m = candidate(row, cut)
                    if m is not None:
                        maxima[tag] = max(maxima[tag], int(m.sum()))
        return cls(detector, mask, level, limit, r, net, cuts, maxima)

    def options(self, im):
        p = np.column_stack(self.detector.locate(im))
        active = material(im, p, self.mask, self.level, self.limit)
        if active is None:
            return {}
        row = active, energy(self.net, p, self.mask.shape, self.r)
        out = {}
        for tag, cut in self.cuts.items():
            m = candidate(row, cut)
            if m is not None and m.sum() > self.maxima[tag]:
                out[tag] = m
        return out

    def refine(self, im, previous):
        m = self.options(im).get("learned")
        return m if m is not None and replace(previous.sum(), m.sum()) else previous
