"""Learn outward material changes on automatically discovered inventories."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_gap import Blends, Portions, select
from .shared_part_bend import Inspector as Previous


def dist(mask):
    return cv.distanceTransform(mask.astype("B"), cv.DIST_L2, 5)


def cutoff(c):
    s = c[:, :, 0]
    cut = cv.threshold((s * 100).astype("B"), 0, 255, cv.THRESH_OTSU)[0] / 100
    return cut


def inputs(im, z):
    x, y, w, h = cv.boundingRect(z.astype("B"))
    sl = np.s_[y : y + h, x : x + w]
    c = im[sl]
    s = cv.cvtColor(c, cv.COLOR_BGR2HSV)[:, :, 1]
    v = c.max(2) - c.min(2)
    return cv.resize(
        np.stack([s, v], 2) * z[sl][:, :, None],
        (w // 4, h // 4),
        interpolation=cv.INTER_AREA,
    ).astype("f") / 100, sl


def edit(c, rng, soft=False):
    s = c[:, :, 0]
    cut = cutoff(c)
    fg = s > cut
    d = dist(fg)
    r = rng.integers(3, 10)
    src = np.argwhere(d > r)
    if not src.size:
        return c, np.zeros_like(s)
    outside = dist(~fg)
    dst = np.argwhere((outside > 0) & (outside <= r))
    if not len(dst):
        return c, np.zeros_like(s)
    y, x = rng.choice(dst)
    if soft:
        src = src[np.argsort(((src - [y, x]) ** 2).sum(1))[:50]]
    j, i = rng.choice(src)
    v, u = np.mgrid[: len(c), : c.shape[1]]
    m = np.hypot(v - y, u - x) < r
    m &= s < cut
    out = c.copy()
    out[m] = c[
        np.clip(j + v[m] - y, 0, len(c) - 1), np.clip(i + u[m] - x, 0, c.shape[1] - 1)
    ]
    if soft:
        alpha = cv.GaussianBlur(m.astype("f"), (3, 3), 0.7)[:, :, None]
        out = out * alpha + c * (1 - alpha)
    return out, m.astype("f")


@torch.random.fork_rng(devices=[])
def train(bank, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pairs = [edit(c, rng) for _ in range(4) for c in bank] + [
        (c, np.zeros(c.shape[:2], "f")) for c in bank
    ]
    x = torch.tensor(np.stack([c for c, m in pairs])).permute(0, 3, 1, 2).contiguous()
    y = torch.tensor(np.stack([m for c, m in pairs]))
    model = nn.Sequential(
        nn.Conv2d(2, 8, 3, padding=1),
        nn.BatchNorm2d(8),
        nn.SiLU(),
        nn.Conv2d(8, 8, 3, padding=2, dilation=2),
        nn.BatchNorm2d(8),
        nn.SiLU(),
        nn.Conv2d(8, 8, 3, padding=4, dilation=4),
        nn.BatchNorm2d(8),
        nn.SiLU(),
        nn.Conv2d(8, 8, 3, padding=8, dilation=8),
        nn.BatchNorm2d(8),
        nn.SiLU(),
        nn.Conv2d(8, 1, 1),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.009)
    for j in range(350):
        ids = torch.randint(len(x), (6,))
        a, b = x[ids], y[ids]
        if j % 2:
            a, b = a.flip(-1), b.flip(-1)
        if j % 4 >= 2:
            a, b = a.flip(-2), b.flip(-2)
        loss = nn.functional.binary_cross_entropy_with_logits(
            model(a)[:, 0], b, pos_weight=torch.tensor(15.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def response(net, c):
    x = torch.tensor(c).permute(2, 0, 1)
    return (
        torch.stack(
            [
                p.flip(d)
                for d, p in zip(
                    [[], [-1], [-2], [-1, -2]],
                    net(torch.stack([x.flip(d) for d in [[], [-1], [-2], [-1, -2]]]))[
                        :, 0
                    ],
                )
            ]
        )
        .mean(0)
        .numpy()
    )


def shape(c):
    """Measure how far vivid material extends beyond a smooth interior."""
    s = c[:, :, 0]
    m = s > cutoff(c)
    if not m.any() or m.all():
        return np.zeros_like(s)
    filled = np.zeros_like(m, "B")
    contours = cv.findContours(m.astype("B"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[
        0
    ]
    cv.drawContours(filled, contours, -1, 1, -1)
    if filled.all():
        return np.zeros_like(s)
    d = dist(filled)
    r = d.max() / 2
    return cv.blur(
        np.maximum(0, (dist(d < r) - r) * filled) * (s > np.median(s[m])), (3, 3)
    )


def accepted(f, g, limit, threshold):
    """The same connected warning must pass both checks."""
    labels = cv.connectedComponents((f > 0).astype("B"))[1]
    hot = np.unique(labels[cv.blur(f, (3, 3)) > limit])
    support = g > threshold
    common = np.intersect1d(hot, labels[support])
    return {
        "shape": support,
        "network": np.isin(labels, hot[hot > 0]),
        "joint": np.isin(labels, common[common > 0]),
    }


@dataclass
class Check:
    zone: np.ndarray
    net: nn.Module
    limit: float
    threshold: float
    methods = ("prior", "shape", "network", "joint")

    @classmethod
    def learn(cls, images, valid, seed):
        zone = inventory_zone(images, valid, seed)
        if zone is None:
            return None
        bank = [inputs(im, zone)[0] for im in images]
        net = train(bank, seed)
        clean = bank + [inputs(im, zone)[0] for im in valid]
        limit = max(cv.blur(response(net, c), (3, 3)).max() for c in clean)
        threshold = max(shape(c).max() for c in clean)
        return cls(zone, net, limit, threshold)

    def predict(self, c):
        return accepted(response(self.net, c), shape(c), self.limit, self.threshold)

    def options(self, image, prior):
        c, sl = inputs(image, self.zone)
        out = {"prior": prior}
        for name, m in self.predict(c).items():
            mask = prior.copy()
            mask[sl] |= cv.resize(m.astype("f"), mask[sl].shape[::-1]) > 0.5
            out[name] = mask
        return out


@dataclass
class Inspector:
    base: Previous
    check: Check | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            Previous.learn(sources, images, valid, seed),
            Check.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior if self.check is None else self.check.options(image, prior)["joint"]
        )


def inventory_zone(images, valid, seed):
    if not len(valid):
        return None
    model = select(images, Blends.learn(images, valid, seed))
    parts = Portions.learn(model, images, valid, seed)
    if len(parts) != 1:
        return None
    zone = (
        cv.resize(
            parts[0].zone.astype("B"),
            images[0].shape[1::-1],
            interpolation=cv.INTER_NEAREST,
        )
        > 0
    )
    if min(cv.boundingRect(zone.astype("B"))[2:]) < 16:
        return None
    return zone
