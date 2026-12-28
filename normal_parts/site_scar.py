"""Identify local surface damage in a learned group of movable parts."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch


def channels(im):
    a = im.astype("f")
    g = cv.cvtColor(a, cv.COLOR_BGR2GRAY)
    out = [
        (a - 128) / 80,
        (a - cv.blur(a, (11, 11))) / 30,
        (g - cv.blur(g, (3, 3)))[:, :, None] / 10,
    ]
    return np.concatenate(out, 2).transpose(2, 0, 1)


def examples(train, region, seed, num=1536):
    rng = np.random.default_rng(seed)
    y, x = np.indices((40, 40)) - 20
    idx = np.argwhere(region)
    data = []
    for i in range(num):
        im = train[i % len(train)]
        v, u = np.clip(idx[rng.integers(len(idx))] - 40, 0, np.array(region.shape) - 80)
        a = cv.resize(
            im[v : v + 80, u : u + 80], (40, 40), interpolation=cv.INTER_AREA
        ).astype("f")

        def noise(n):
            return cv.resize(
                rng.standard_normal((n, n)).astype("f"),
                (40, 40),
                interpolation=cv.INTER_CUBIC,
            )

        t = rng.uniform(0, np.pi)
        dx = x * np.cos(t) + y * np.sin(t) + rng.uniform(-8, 8)
        dy = (
            y * np.cos(t)
            - x * np.sin(t)
            + rng.uniform(-8, 8)
            + noise(4) * rng.uniform(0, 2)
        )
        w = rng.uniform(1, 9)
        d = (1 - np.hypot(dx / rng.uniform(4, 17), dy / w)) * w + noise(10) * 0.65
        alpha = np.clip(d + 0.6, 0, 1)
        if i % 4 == 0:
            alpha *= 0
        b = a * rng.uniform(0.25, 0.85) + rng.normal(size=3) * 20
        if rng.random() < 0.4:
            b = rng.uniform(20, 245, 3) + a * 0.15
        b += noise(16)[:, :, None] * rng.uniform(0, 20)
        obs = a + (b.clip(0, 255) - a) * alpha[:, :, None]
        if rng.random() < 0.6:
            obs += (
                np.clip(1 - abs(d + 1) * 0.6, 0, 1)[:, :, None]
                * rng.uniform(15, 100)
                * (i % 4 != 0)
            )
        data.append(np.vstack([channels(obs.clip(0, 255)), alpha[None].astype("f")]))
    return torch.from_numpy(np.stack(data))


def fit(data, seed):
    nn = torch.nn
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        layers = []
        for i, d in enumerate([1, 1, 2, 4, 2, 1]):
            layers.extend(
                [nn.Conv2d(7 if not i else 16, 16, 3, padding=d, dilation=d), nn.SiLU()]
            )
        net = nn.Sequential(*layers, nn.Conv2d(16, 1, 1)).to(
            memory_format=torch.channels_last
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(600):
            batch = data[torch.randint(len(data), (12,))]
            pred = net(batch[:, :7])
            loss = nn.functional.binary_cross_entropy_with_logits(
                pred[:, :, 4:-4, 4:-4], batch[:, 7:, 4:-4, 4:-4]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def probability(net, im, region):
    x, y, w, h = cv.boundingRect(region.astype("B"))
    x = max(0, x - 20)
    y = max(0, y - 20)
    sub = im[y : y + h + 40, x : x + w + 40]
    z = cv.resize(sub, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
    q = net(torch.from_numpy(channels(z))[None])[0, 0].sigmoid().numpy()
    p = np.zeros(region.shape, "f")
    p[y : y + h + 40, x : x + w + 40] = cv.resize(q, sub.shape[:2][::-1])
    return p * region


def bins(im):
    a = im.astype("i") // 4
    return (a[:, :, 0] * 64 + a[:, :, 1]) * 64 + a[:, :, 2]


def detail(im, reg):
    x, y, w, h = cv.boundingRect(reg.astype("B"))
    g = cv.cvtColor(im[y : y + h, x : x + w], cv.COLOR_BGR2GRAY).astype("f")
    b = cv.cornerEigenValsAndVecs(g, 7, 3)[:, :, 1]
    f = np.zeros(reg.shape, "f")
    f[y : y + h, x : x + w] = np.sqrt(np.maximum(b, 0))
    return f


def maps(net, im, region, hist, size):
    p = probability(net, im, region)
    rarity = region / np.sqrt(1.0 + hist[bins(im)]).astype("f")
    rough = detail(im, region) * rarity
    return [cv.blur(z, (size, size)) * region for z in (p, rough, p * rough)]


def outline(field):
    y, x = np.unravel_index(field.argmax(), field.shape)
    _, labels = cv.connectedComponents((field > field.max() * 0.5).astype("B"))
    return labels == labels[y, x]


@dataclass
class Scar:
    net: object
    region: np.ndarray
    hist: np.ndarray
    size: int
    limits: np.ndarray
    median: float
    names = ("scar_neural", "scar_detail", "scar_joint", "scar_supported")

    @classmethod
    def learn(cls, model, train, val, seed):
        if (
            model is None
            or not len(train)
            or not len(val)
            or min(train[0].shape[:2]) < 80
        ):
            return None
        region = model.crowd.part
        if not region.any():
            return None
        net = fit(examples(train, region, seed), seed)
        hist = np.sum(
            [np.bincount(bins(im)[region], minlength=64**3) for im in train[::3]], 0
        )
        size = max(3, 2 * (model.crowd.radius // 4) - 1)
        scores = np.array(
            [[a.max() for a in maps(net, im, region, hist, size)] for im in val]
        )
        return cls(net, region, hist, size, scores.max(0), np.median(scores[:, 1]))

    def options(self, im, m):
        if m.any():
            return [m] * len(self.names)
        fields = maps(self.net, im, self.region, self.hist, self.size)
        return self.review(fields, m)

    def review(self, fields, m):
        out = [
            outline(a) if a.max() > t else m
            for a, t in zip(fields, self.limits, strict=True)
        ]
        _, rough, joint = fields
        peak = np.unravel_index(joint.argmax(), joint.shape)
        return out + [out[-1] if rough[peak] > self.median else m]
