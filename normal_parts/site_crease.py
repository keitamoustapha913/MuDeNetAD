"""Learn rough texture adjoining an opening from disturbed healthy crops."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch


def features(g):
    fields = [g / 100 - 1]
    for n in (3, 7):
        a, b = cv.split(cv.cornerEigenValsAndVecs(g, n, 3))[:2]
        fields.extend([np.log1p(np.maximum(0, z)) / 4 - 1 for z in [a, b]])
        fields.append(cv.blur(abs(g - cv.blur(g, (3, 3))), (n, n)) / 6)
    return np.stack(fields)


def examples(train, seed, num=1024):
    rng = np.random.default_rng(seed)
    rows = []
    u, v = np.indices((40, 40))
    for i in range(num):
        im = train[i % len(train)]
        y, x = rng.integers(0, np.maximum(1, np.array(im.shape[:2]) - 40))
        g = cv.cvtColor(im[y : y + 40, x : x + 40], cv.COLOR_BGR2GRAY).astype("f")
        t = rng.uniform(0, np.pi)
        z = (u - 20) * np.cos(t) + (v - 20) * np.sin(t)
        d = (u - 20) * np.sin(t) - (v - 20) * np.cos(t)

        def noise(n):
            return cv.resize(
                rng.standard_normal((n, n)).astype("f"),
                (40, 40),
                interpolation=cv.INTER_CUBIC,
            )

        w = np.abs(z + noise(4) * 3 + rng.uniform(-7, 7))
        alpha = np.clip(rng.uniform(3, 10) - w, 0, 1) * np.clip(
            rng.uniform(8, 28) - abs(d), 0, 1
        )
        if i % 4 == 0:
            alpha *= 0
        b = (
            g
            + noise(6) * rng.uniform(5, 25)
            + noise(20) * rng.uniform(6, 20)
            + noise(40) * rng.uniform(1, 7)
        )
        g = (g + (b.clip(0, 255) - g) * alpha).astype("f")
        rows.append(np.vstack([features(g), alpha[None].astype("f")]))
    return torch.from_numpy(np.stack(rows))


def fit(train, s):
    nn = torch.nn
    data = examples(train, s)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(s)
        net = nn.Sequential(
            nn.Conv2d(7, 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 12, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(12, 8, 3, padding=3, dilation=3),
            nn.SiLU(),
            nn.Conv2d(8, 1, 1),
        ).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=0.005)
        for _ in range(400):
            batch = data[torch.randint(len(data), (12,))]
            pred = net(batch[:, :7])
            loss = nn.functional.binary_cross_entropy_with_logits(
                pred[:, :, 4:-4, 4:-4], batch[:, 7:, 4:-4, 4:-4]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


def roi(m, r):
    x, y, w, h = cv.boundingRect(m.astype("B"))
    return np.s_[max(0, y - r) : y + h + r, max(0, x - r) : x + w + r]


@torch.no_grad()
def probability(net, im, m):
    r = roi(m, 80)
    p = np.zeros(m.shape, "f")
    g = cv.cvtColor(im[r], cv.COLOR_BGR2GRAY).astype("f")
    p[r] = net(torch.from_numpy(features(g))[None]).sigmoid().numpy()[0, 0]
    return p


def grow(m, p, t, dist):
    r = roi(m, dist + 10)
    d = cv.distanceTransform((~m[r]).astype("B"), cv.DIST_L2, 5)
    a = ((p[r] > t) & (d < dist)).astype("B")
    n, labels = cv.connectedComponents(
        cv.morphologyEx(a, cv.MORPH_CLOSE, np.ones((5, 5), "B"))
    )
    hit = np.bincount(labels[d < 4], minlength=n)
    hit[0] = 0
    out = m.copy()
    out[r] |= hit[labels] >= 5
    return out


def bridge(m, a, diam):
    c = (
        cv.morphologyEx(
            a.astype("B"),
            cv.MORPH_CLOSE,
            cv.getStructuringElement(cv.MORPH_ELLIPSE, (diam, diam)),
        )
        > 0
    )
    return a | (c & (cv.dilate((a & ~m).astype("B"), np.ones((diam, diam), "B")) > 0))


@dataclass
class Crease:
    net: object
    radius: float
    names = ("crease_texture", "crease_bridge")

    @classmethod
    def learn(cls, area, train, seed):
        if area is None or not len(train) or min(train[0].shape[:2]) < 40:
            return None
        return cls(fit(train[::4], seed), area.inv.pop.radius)

    def options(self, im, m):
        r = self.radius
        if (
            not 0 < m.sum() < 100 * r * r
            or (cv.cvtColor(im, cv.COLOR_BGR2GRAY)[m] < 18).mean() < 0.55
        ):
            return [m, m]
        if cv.distanceTransform(m.astype("B"), cv.DIST_L2, 5).max() < r / 2:
            return [m, m]
        p = probability(self.net, im, m)
        a = grow(m, p, 0.7, round(5 * r))
        return [a, bridge(m, a, round(1.5 * r) | 1)]
