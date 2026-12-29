"""Follow rough edges connected to a detected silhouette loss."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch


def features(im):
    g = (
        cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
        if im.ndim == 3
        else im.astype("f")
    )
    a = cv.Sobel(g, cv.CV_32F, 1, 0) / 8
    b = cv.Sobel(g, cv.CV_32F, 0, 1) / 8
    hp = abs(g - cv.GaussianBlur(g, (0, 0), 1.2))
    xs = []
    for w in [5, 13, 29]:

        def avg(x, w=w):
            return cv.blur(x, (w, w))

        aa, bb, ab = avg(a * a), avg(b * b), avg(a * b)
        eig = np.sqrt(np.maximum(0, (aa + bb - np.hypot(aa - bb, 2 * ab)) / 2))
        xs.extend(
            [
                avg(g),
                avg(hp),
                eig,
                np.sqrt(np.maximum(0, aa + bb)),
                cv.dilate(g, np.ones((w, w), "B")),
            ]
        )
    return np.log1p(np.stack(xs, 2))


def examples(images, seed):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[-40:40, -40:40]
    out = []
    for im in images:
        u, v = rng.integers(0, np.array(im.shape[:2]) - 80)
        z = cv.cvtColor(im[u : u + 80, v : v + 80], cv.COLOR_BGR2GRAY).astype("f")
        ang = rng.uniform(-np.pi, np.pi)
        d = x * np.cos(ang) + y * np.sin(ang)

        def noise(n):
            return cv.resize(
                rng.standard_normal((n, n)).astype("f"),
                (80, 80),
                interpolation=cv.INTER_CUBIC,
            )

        rough = noise(12) * 3 + noise(38) * 1.5 + noise(80) * 0.4
        mask = d + rough < 0
        z1 = np.where(
            mask,
            np.roll(z, tuple(rng.integers(-25, 26, 2)), (0, 1)) * rng.uniform(0.2, 1.3),
            z,
        )
        edge = np.exp(-(((d + rough) / rng.uniform(1, 6)) ** 2))
        altered = np.clip(
            z1 + edge * (noise(32) * rng.uniform(12, 65) + rng.uniform(-20, 40)), 0, 255
        )
        ids = np.flatnonzero((abs(d + rough) < 2) & (abs(x) < 25) & (abs(y) < 25))
        if not len(ids):
            continue
        ids = rng.choice(ids, 100)
        out.append([features(a).reshape(-1, 15)[ids] for a in (z, altered)])
    if not out:
        return None
    return np.stack(out).transpose(1, 0, 2, 3).reshape(2, -1, 15)


def fit(data, seed, steps=400):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        nn = torch.nn
        a = torch.tensor(data)
        avg = a.mean((0, 1))
        sd = a.std((0, 1)).clamp_min(0.01)
        a = (a - avg) / sd
        net = nn.Sequential(
            nn.Linear(15, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.005)
        for _ in range(steps):
            logits = net(a[:, torch.randint(a.shape[1], (256,))]).squeeze(-1)
            loss = (
                nn.functional.softplus(logits[0]).mean()
                + nn.functional.softplus(-logits[1]).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval(), avg, sd


@torch.no_grad()
def logits(model, x):
    net, avg, sd = model
    return net((torch.from_numpy(x) - avg) / sd).squeeze(-1).numpy()


def follow(prior, field, width):
    # Only grow through a connected region with a strong response of its own.
    count, labels = cv.connectedComponents((field > 3).astype("B"))
    touches = np.bincount(labels[prior], minlength=count) > 0
    support = np.bincount(labels[field > 5], minlength=count)
    touches[0] = False
    return prior | (touches & (support >= width))[labels]


@dataclass
class RaggedEdge:
    model: tuple

    @classmethod
    def learn(cls, train, seed):
        if not len(train) or min(train.shape[1:3]) <= 80:
            return None
        data = examples(train, seed)
        return cls(fit(data, seed)) if data is not None else None

    def predict(self, image, prior, width):
        if not prior.any():
            return prior
        size = 2 * (width // 2) + 1
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))
        near = cv.dilate(prior.astype("B"), kernel) > 0
        field = np.zeros(prior.shape, "f")
        field[near] = logits(self.model, features(image)[near])
        return follow(prior, field, width)
