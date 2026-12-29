"""Learn to recognize changes of scale in recurring components."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .peak_set import gradient, scan


def radialmap(im, peaks, r):
    theta = np.arange(128) * np.pi / 64
    grid = peaks[:, None, None, 1:] + (np.arange(80) * r / 20)[
        :, None, None
    ] * np.stack((np.cos(theta), np.sin(theta)), -1)
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    v = (
        cv.remap(g, grid.reshape(-1, 128, 2).astype("f"), None, cv.INTER_LINEAR)
        .reshape(len(peaks), 80, 128)
        .astype("f")
    )
    return v


def hcenters(im, p, r):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    grad = cv.magnitude(cv.Sobel(g, cv.CV_32F, 1, 0), cv.Sobel(g, cv.CV_32F, 0, 1))
    d = cv.distanceTransform(np.uint8(grad < 55), cv.DIST_L2, 5)
    out = p.copy()
    for row in out:
        x, y = np.rint(row[1:]).astype(int)
        left, top = max(0, x - r), max(0, y - r)
        z = d[top : y + r + 1, left : x + r + 1]
        _, a, _, (u, v) = cv.minMaxLoc(z)
        row[:] = a, left + u, top + v
    return out


def edgestats(v):
    # Locate a consistent outward increase in brightness.
    step = v[..., 4:, :] - v[..., :-4, :]
    q = np.mean(np.clip(step / 35, -1, 1), axis=-1)
    m = q[..., :33]
    return m.max(-1), m.argmax(-1) + 2


def holefeatures(v):
    return np.stack(
        (
            v.mean(-1),
            v.std(-1),
            np.mean(
                np.clip(
                    (v - np.take(v, np.maximum(0, np.arange(v.shape[-2]) - 4), axis=-2))
                    / 35,
                    -1,
                    1,
                ),
                axis=-1,
            )
            * 50,
        ),
        -2,
    ).astype("f")


def holefit(bank, count, seed, *, shrink=False):
    nn = torch.nn
    x = (
        torch.tensor(holefeatures(bank if shrink else bank[:, :, :40])).flatten(0, 1)
        / 64
    )
    pos = torch.arange(len(x)) % bank.shape[1] < count
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Flatten(), nn.Linear(114, 48), nn.SiLU(), nn.Linear(48, 1)
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        for _ in range(500):
            ids = torch.randint(len(x), (128,))
            b = pos[ids] & (torch.rand(128) > 0.45)
            factor = (
                0.5 + 0.28 * torch.rand(128) if shrink else 1.45 + 0.7 * torch.rand(128)
            )
            scale = torch.where(b, factor, 1.0)
            r = torch.arange(38)[None, :] / scale[:, None]
            i = r.long()
            row = x[ids].transpose(1, 2)
            a = torch.arange(128)[:, None]
            z = torch.lerp(row[a, i], row[a, i + 1], (r - i)[..., None]).transpose(1, 2)
            z[:, 0, :] += torch.randn(128, 1) * 0.12
            y = model(z)
            loss = nn.functional.binary_cross_entropy_with_logits(y[:, 0], b.float())
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def holepred(model, v):
    x = holefeatures(v[..., :40, :])[..., :38]
    return model(torch.tensor(x.reshape(-1, 3, 38)) / 64).numpy().reshape(*v.shape[:-2])


def outline(shape, center, v, inner, r):
    drop = np.clip((v[:-5] - v[5:]) / 35, -1, 1)
    start = max(27, int(inner) + 2)
    outer = start + 2 + drop[start:].mean(1).argmax()
    x, y = center
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    radius = np.hypot(xx - x, yy - y) * 20 / r
    return (radius >= inner) & (radius <= outer)


def sample(im, pop, refine):
    peaks = scan(gradient(im), pop.radius, pop.count + 3)
    if refine:
        peaks = hcenters(im, peaks, round(pop.radius * 1.1))
    return peaks, radialmap(im, peaks, 2 * pop.radius)


@dataclass
class RingScale:
    names = ("scale_union", "ring_scale")
    pop: object
    net: object
    strength: float
    limit: float

    @classmethod
    def learn(cls, area, train, val, seed):
        if area is None or not len(val) or not len(train):
            return None
        return cls.from_population(area.inv.pop, train, val, seed)

    @classmethod
    def from_population(cls, pop, train, val, seed):
        bank = np.stack([sample(im, pop, False)[1] for im in train[::4]])
        net = holefit(bank, pop.count, seed)
        valid = np.stack([sample(im, pop, True)[1] for im in val])
        strength, _ = edgestats(valid)
        floor = np.percentile(strength[:, : pop.count], 5)
        if floor <= 0:
            return None
        limit = holepred(net, valid)[strength >= floor].max(initial=0)
        return cls(pop, net, floor, limit)

    def review(self, prior, peaks, views):
        confidence, inner = edgestats(views)
        select = (confidence >= self.strength) & (
            holepred(self.net, views) > self.limit
        )
        if not select.any():
            return [prior, prior]
        mask = np.zeros_like(prior)
        for i in np.flatnonzero(select):
            mask |= outline(
                prior.shape, peaks[i, 1:], views[i], inner[i], 2 * self.pop.radius
            )
        return [prior | mask, mask]

    def options(self, im, prior):
        return self.review(prior, *sample(im, self.pop, True))
