"""Learn local damage outlines from the frequency of neighboring color pairs."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.spatial import cKDTree


def code(im):
    a = (
        cv.resize(im, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA).astype("i")
        // 32
    )
    return (a[:, :, 0] * 8 + a[:, :, 1]) * 8 + a[:, :, 2]


def pairs(x, k):
    return (x[:, :-k] * 512 + x[:, k:], x[:-k] * 512 + x[k:])


def frequencies(train):
    c = np.zeros(512**2, "f")
    for im in train[::4]:
        for a in pairs(code(im), 2):
            c += np.bincount(a.ravel(), minlength=len(c))
    c = c.reshape(512, 512)
    c = c + c.T
    return (1 / (c + 1) ** 0.5).ravel()


def transitions(x, tab):
    a, b = pairs(x, 2)
    u, v = tab[a], tab[b]
    return (
        cv.copyMakeBorder(u, 0, 0, 1, 1, cv.BORDER_REPLICATE),
        cv.copyMakeBorder(v, 1, 1, 0, 0, cv.BORDER_REPLICATE),
    )


def channels(x, t):
    ax, ay = transitions(x, t)
    return np.stack(
        [np.log1p(ax * 100), np.log1p(ay * 100), np.log1p(t[x * 513] * 100)]
    )


def examples(train, t, seed, num=768):
    rng = np.random.default_rng(seed)
    rows = []
    y, x = np.indices((24, 24)) - 12
    for i in range(num):
        im = train[i % len(train)]
        v, u = rng.integers(0, np.array(im.shape[:2]) - 48 + 1)
        a = cv.resize(
            im[v : v + 48, u : u + 48], (24, 24), interpolation=cv.INTER_AREA
        ).astype("f")
        angle = rng.uniform(0, np.pi)
        dx = x * np.cos(angle) + y * np.sin(angle) + rng.uniform(-6, 6)
        dy = y * np.cos(angle) - x * np.sin(angle) + rng.uniform(-6, 6)
        w = rng.uniform(1, 6)
        alpha = np.clip((1 - np.hypot(dx / rng.uniform(3, 10), dy / w)) * w + 0.5, 0, 1)
        if i % 3 == 0:
            alpha *= 0
        z = rng.uniform(0, 255, 3)
        if i % 2 == 0:
            z = a * rng.uniform(0.05, 0.75)
        obs = (a + (z - a) * alpha[:, :, None]).clip(0, 255).astype("i") // 32
        code = (obs[:, :, 0] * 8 + obs[:, :, 1]) * 8 + obs[:, :, 2]
        rows.append(np.vstack([channels(code, t), alpha[None].astype("f")]))
    return torch.from_numpy(np.stack(rows))


def fit(data, seed):
    nn = torch.nn
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(8, 8, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(8, 1, 3, padding=1),
        ).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(model.parameters(), lr=0.008)
        for _ in range(250):
            b = data[torch.randint(len(data), (16,))]
            pred = model(b[:, :3])
            loss = nn.functional.binary_cross_entropy_with_logits(
                pred[:, :, 3:-3, 3:-3], b[:, 3:, 3:-3, 3:-3]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model.eval()


@torch.no_grad()
def probability(model, t, im):
    x = channels(code(im), t)
    return model(torch.from_numpy(x)[None])[0, 0].sigmoid().numpy()


def outline(z, shape, cut):
    a = cv.resize(z, shape[::-1])
    x = np.unravel_index(a.argmax(), a.shape)
    if a[x] <= 0:
        return np.zeros(shape, bool)
    _, labels = cv.connectedComponents((a > cut * a[x]).astype("B"))
    return labels == labels[x]


def scales(im, tab):
    a, b = transitions(code(im), tab)
    f = a + b
    return [cv.blur(f, (w, w)) for w in (3, 7, 13, 23)]


def context(im):
    a = cv.resize(im, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA).astype("f")
    avg = cv.blur(a, (13, 13))
    rms = cv.blur(a * a, (13, 13)) ** 0.5
    return np.concatenate([avg[::3, ::3], rms[::3, ::3]], -1)


def unfamiliar(train, val, im, peak):
    v, u = np.asarray(peak) // 3
    area = np.s_[max(0, v - 4) : v + 5, max(0, u - 4) : u + 5]
    tree = cKDTree(train[:, area[0], area[1]].reshape(-1, 6))

    def distance(x):
        return tree.query(x.reshape(len(x), -1, 6))[0].mean(1)

    limit = distance(val[:, area[0], area[1]]).max()
    return distance(context(im)[area][None])[0] > 2 * limit


@dataclass
class Neighbor:
    tab: np.ndarray
    limits: np.ndarray
    net: object
    train: np.ndarray
    val: np.ndarray
    names = ("neighbor_broad", "neighbor_compact", "neighbor_neural", "neighbor_local")

    @classmethod
    def learn(cls, train, val, seed):
        if not len(train) or not len(val) or min(train[0].shape[:2]) < 48:
            return None
        tab = frequencies(train)
        high = np.max([[f.max() for f in scales(im, tab)] for im in val], 0)
        return cls(
            tab,
            high,
            fit(examples(train, tab, seed), seed),
            np.stack([context(im) for im in train[::4]]),
            np.stack([context(im) for im in val]),
        )

    def options(self, im, m):
        if m.any():
            return [m] * len(self.names)
        fields = scales(im, self.tab)
        active = np.array([f.max() for f in fields]) > self.limits
        if active[:3].all():
            raw = outline(fields[1], m.shape, 0.25)
            refined = outline(
                fields[1] * probability(self.net, self.tab, im), m.shape, 0.25
            )
            return [raw, raw, refined, refined]
        if active[1:].all():
            wide = outline(fields[2], m.shape, 0.25)
            peak = np.unravel_index(fields[2].argmax(), fields[2].shape)
            return [
                wide,
                m,
                m,
                wide if unfamiliar(self.train, self.val, im, peak) else m,
            ]
        return [m] * len(self.names)
