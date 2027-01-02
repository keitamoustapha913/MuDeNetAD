"""Learn outward changes from several interior depths and local color."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_protrusion as rim


def features(c):
    """Compare observed foreground with five estimates of its smooth outline."""
    s = c[:, :, 0]
    m = s > rim.cutoff(c)
    filled = np.zeros_like(m, "B")
    contours = cv.findContours(m.astype("B"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[
        0
    ]
    cv.drawContours(filled, contours, -1, 1, -1)
    d = np.zeros_like(s) if filled.all() else rim.dist(filled)
    scale = max(d.max(), 1)
    vals = [
        s,
        c[:, :, 1],
        s - np.median(s[m]) if m.any() else s,
        m.astype("f"),
        d / scale,
    ]
    for f in [0.2, 0.35, 0.5, 0.65, 0.8]:
        r = scale * f
        z = rim.dist(d < r) - r
        vals.extend(
            [
                np.clip(z, -scale, scale) / scale,
                cv.blur(np.maximum(0, z) * m, (3, 3)) / scale,
            ]
        )
    return np.stack(vals, -1)


@torch.random.fork_rng(devices=[])
def train(bank, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = []
    y = []
    for i, c in enumerate(bank * 4):
        u, m = rim.edit(c, rng, soft=i >= 2 * len(bank))
        if not m.any():
            continue
        for f, tgt in [(features(u), m), (features(c), np.zeros_like(m))]:
            for v, n, positive in [
                (f[tgt > 0], 48, True),
                (f[(tgt == 0) & (f[:, :, 3] > 0)], 128, False),
                (f[tgt == 0], 128, False),
            ]:
                if not len(v):
                    continue
                x.append(v[rng.integers(len(v), size=n)])
                y.extend([float(positive)] * n)
    if not x:
        return None
    x = torch.tensor(np.concatenate(x))
    y = torch.tensor(y)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 32),
        nn.SiLU(),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.007)
    for _ in range(900):
        ids = torch.randint(len(x), (512,))
        loss = nn.functional.binary_cross_entropy_with_logits(net(x[ids])[:, 0], y[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def response(net, c):
    return net(torch.tensor(features(c)))[:, :, 0].numpy()


def proposals(net, c):
    f = response(net, c)
    n, labels = cv.connectedComponents((f > 0).astype("B"))
    for i in range(1, n):
        m = labels == i
        z = f[m]
        s, v = c[m].T
        yield (
            np.array(
                [z.max(), z.mean(), z.std(), s.mean(), s.std(), v.mean(), v.std()], "f"
            ),
            m,
        )


@dataclass
class Reviewer:
    net: nn.Module
    mean: torch.Tensor
    std: torch.Tensor

    @torch.no_grad()
    def __call__(self, row):
        return self.net((torch.tensor(row) - self.mean) / self.std).item()


@torch.random.fork_rng(devices=[])
def linear(neg, pos, seed):
    torch.manual_seed(seed)
    x = torch.tensor(np.stack(neg + pos))
    a = x.mean(0)
    b = x.std(0).clamp(min=0.01)
    x = (x - a) / b
    net = nn.Linear(x.shape[1], 1)
    opt = torch.optim.AdamW(net.parameters(), lr=0.006)
    for _ in range(400):
        ids = torch.cat(
            [torch.randint(len(neg), (32,)), torch.randint(len(neg), len(x), (32,))]
        )
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x[ids]).flatten(), (ids >= len(neg)).float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return Reviewer(net.eval(), a, b)


def chroma_limit(bank):
    c = np.concatenate(bank)
    values = c[:, :, 1][c[:, :, 0] > rim.cutoff(c)]
    if not values.size:
        return None
    return cv.threshold((values * 100).astype("B"), 0, 255, cv.THRESH_OTSU)[0] / 100


@dataclass
class Check:
    zone: np.ndarray
    net: nn.Module
    review: Reviewer
    peak: float
    limit: float
    chroma: float
    methods = ("prior", "peak", "linear", "joint")

    @classmethod
    def learn(cls, images, valid, seed):
        zone = rim.inventory_zone(images, valid, seed)
        if zone is None:
            return None
        bank = [rim.inputs(im, zone)[0] for im in images]
        chroma = chroma_limit(bank)
        if chroma is None:
            return None
        net = train(bank, seed)
        if net is None:
            return None
        clean = bank + [rim.inputs(im, zone)[0] for im in valid]
        neg = [v for c in clean for v, _ in proposals(net, c)]
        pos = []
        rng = np.random.default_rng(119)
        for c in clean:
            for i in range(4):
                u, target = rim.edit(c, rng, soft=i >= 2)
                for v, m in proposals(net, u):
                    if target[m].mean() > 0.5:
                        pos.append(v)
        if not pos or not neg:
            return None
        review = linear(neg, pos, seed)
        return cls(
            zone, net, review, max(v[0] for v in neg), max(map(review, neg)), chroma
        )

    def predict(self, c):
        out = {n: np.zeros(c.shape[:2], bool) for n in self.methods[1:]}
        for v, m in proposals(self.net, c):
            if v[0] > self.peak:
                out["peak"] |= m
            if self.review(v) > self.limit:
                out["linear"] |= m
                if v[5] > self.chroma:
                    out["joint"] |= m
        return out

    def options(self, image, prior):
        c, sl = rim.inputs(image, self.zone)
        out = {"prior": prior}
        for name, m in self.predict(c).items():
            mask = prior.copy()
            mask[sl] |= cv.resize(m.astype("f"), mask[sl].shape[::-1]) > 0.5
            out[name] = mask
        return out


@dataclass
class Inspector:
    base: rim.Previous
    check: Check | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            rim.Previous.learn(sources, images, valid, seed),
            Check.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior if self.check is None else self.check.options(image, prior)["joint"]
        )
