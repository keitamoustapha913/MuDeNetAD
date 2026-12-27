"""Find repeated positions inside a compartment and learn a consistent inventory."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .materials import compartments, saturation


def positions(mask, train, level):
    y, x = np.nonzero(mask)
    axis = int(np.ptp(x) > np.ptp(y))
    w = min(np.ptp(x), np.ptp(y))
    d = np.mean(
        [
            cv.distanceTransform(
                np.uint8(mask & (saturation(im) > level)), cv.DIST_L2, 5
            )
            for im in train[::5]
        ],
        0,
    )
    if d.max() < 0.08 * w:
        return []
    profile = d.max(1 - axis)
    size = max(1, int(w / 10))
    smooth = cv.GaussianBlur(profile[:, None], (1, 0), sigmaX=size, sigmaY=size)[:, 0]
    peaks = np.flatnonzero(
        (
            smooth
            == cv.dilate(smooth[:, None], np.ones((2 * size + 1, 1), "uint8"))[:, 0]
        )
        & (smooth > 0.5 * smooth.max())
    )
    if len(peaks) < 2:
        return []
    grid = np.indices(mask.shape)[axis]
    ids = np.abs(grid[:, :, None] - peaks).argmin(2)
    return [mask & (ids == k) for k in range(len(peaks))]


def describe(im, slots, level):
    sat = saturation(im)
    fg = sat > level
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    tex = cv.absdiff(gray, cv.blur(gray, (7, 7)))
    hsv = cv.cvtColor(im, cv.COLOR_BGR2HSV)
    values = np.dstack([im, hsv, tex])
    out = []
    for slot in slots:
        m = fg & slot
        a = values[m] if m.any() else values[slot]
        out.append(
            np.r_[
                m.sum() / slot.sum(),
                a.mean(0),
                a.std(0),
                np.percentile(a, [10, 50, 90], axis=0).ravel(),
            ]
        )
    return np.array(out)


def inventory(x, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.tensor(x, dtype=torch.float32)
        net = nn.Sequential(
            nn.Linear(x.size(-1), 32), nn.SiLU(), nn.Linear(32, 1), nn.Sigmoid()
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(500):
            y = net(x)[:, :, 0]
            loss = y.sum(1).var() - y.var() + 0.5 * (y * (1 - y)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


class Portion:
    @classmethod
    def learn(cls, slots, level, train, val, seed):
        a, b = [
            np.stack([describe(im, slots, level) for im in images])
            for images in (train, val)
        ]
        self = cls()
        self.slots = slots
        self.level = level
        self.mean = a.mean((0, 1))
        self.std = a.std((0, 1)).clip(0.001)
        self.low = np.minimum(a[:, :, 0].min(0), b[:, :, 0].min(0))
        best = np.inf
        for offset in range(6):
            net = inventory((a - self.mean) / self.std, seed + offset)
            p = self.prob(net, a)
            count = round(p.sum(1).mean())
            if count in (0, len(slots)):
                continue
            q = self.prob(net, b)
            error = max(abs(q.sum(1) - count).max(), abs(p.sum(1) - count).max())
            if error < best:
                best = error
                self.count = count
                self.net = net
        if best >= 0.5:
            return None
        self.error = float(best)
        return self

    @torch.no_grad()
    def prob(self, net, z):
        x = torch.tensor((z - self.mean) / self.std, dtype=torch.float32)
        return net(x).numpy()[..., 0]

    def options(self, im):
        z = describe(im, self.slots, self.level)
        p = self.prob(self.net, z)
        empty = z[:, 0] < self.low * 0.5
        observed = p > 0.5
        flags = empty.copy()
        for kind, n in ((True, self.count), (False, len(p) - self.count)):
            assigned = (observed == kind) & ~empty
            if assigned.sum() > n:
                flags |= assigned
        opts = {}
        if flags.any():
            opts["inventory"] = np.logical_or.reduce(
                [s for s, f in zip(self.slots, flags, strict=True) if f]
            )
            if not empty.any() and abs(p.sum() - self.count) > 0.75:
                opts["type"] = opts["inventory"]
            if empty.any():
                opts["empty"] = opts["inventory"]
        return opts


def discover(base, train, val, seed):
    level, masks = compartments(train)
    models = []
    for region, mask in zip(base.groups["whole"], masks, strict=True):
        slots = positions(mask, train, level)
        if slots:
            model = Portion.learn(slots, level, train, val, seed)
            if model:
                model.region = (
                    cv.resize(
                        np.uint8(region.mask),
                        train.shape[1:3][::-1],
                        interpolation=cv.INTER_NEAREST,
                    )
                    > 0
                )
                models.append(model)
    return models
