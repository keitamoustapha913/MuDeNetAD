"""Learn disproportionate ends from synthetic distortions of normal mobile parts."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .extent_dense import teachers
from .extent_sets import modes, proposals

# Express all patches in the same frame, with the shorter recurring length at 115.
Y, X = np.mgrid[-32:33, -14:135]


def sample(im, p, d):
    grid = (
        p[:, None, None]
        + d[:, None, None] * X[..., None]
        + d[:, None, None, ::-1] * [1, -1] * Y[..., None]
    )
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    return cv.remap(
        gray, grid.reshape(-1, 149, 2).astype("f"), None, cv.INTER_LINEAR
    ).reshape(len(p), 65, 149)


def candidates(im, size):
    r = proposals(im)
    r = r[
        (r[:, 0] >= 0.52 * size) & (r[:, 0] <= 0.85 * size) & (r[:, 1] > 9 * size / 115)
    ]
    r = np.repeat(r, 2, axis=0)
    r[1::2, 4] += np.pi
    d = np.stack([np.cos(r[:, 4]), np.sin(r[:, 4])], 1)
    p = r[:, 2:4] - d * r[:, :1] / 2
    d *= size / 115
    a = sample(im, p, d) if len(r) else np.empty((0, 65, 149), "B")
    return a, p, d


def correlation(a, ref):
    x = a[:, 12:53, 4:86].astype("f").reshape(len(a), -1)
    t = ref[12:53, 4:86].astype("f").ravel()
    x -= x.mean(1, keepdims=True)
    t -= t.mean()
    return x @ t / (np.linalg.norm(x, axis=1) * np.linalg.norm(t)).clip(1)


def examples(images, sizes):
    rows = []
    for im in images:
        pair = teachers(im, sizes)
        if pair is None:
            continue
        start, p = pair[0]
        length = np.linalg.norm(start - p)
        if length > 0:
            rows.append(
                sample(im, p[None], (start - p)[None] / length * (sizes[0] / 115))[0]
            )
    return np.asarray(rows)


def fit(tr, bank, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        nn = torch.nn
        net = nn.Sequential(
            nn.Conv2d(1, 8, 5, 2, 2),
            nn.SiLU(),
            nn.Conv2d(8, 12, 5, 2, 2),
            nn.SiLU(),
            nn.Conv2d(12, 12, 3, 2, 1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((3, 4)),
            nn.Flatten(),
            nn.Linear(144, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        t = torch.from_numpy(np.concatenate([tr, bank])).float()[:, None] / 128 - 1
        b = torch.from_numpy(bank).float()[:, None] / 128 - 1
        n = 24
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, 65), torch.linspace(-1, 1, 149), indexing="ij"
        )
        for _ in range(250):
            a = t[torch.randint(len(t), (n,))]
            z = b[torch.randint(len(b), (n,))]

            def r():
                return torch.rand(n, 1, 1)

            grid = torch.stack(
                [
                    (x - 0.5) * (0.6 + r() * 0.3) + 0.5 + r() * 0.12 - 0.06,
                    y * (0.58 + r() * 0.22) + r() * 0.12 - 0.06,
                ],
                -1,
            )
            h = nn.functional.grid_sample(z, grid, align_corners=True)
            h = h * (0.25 + 0.6 * r()[:, None]) + r()[:, None] * 0.3
            mixed = torch.where((x > 0.28 + r() * 0.09)[:, None], h, z)
            m = torch.cat([a, mixed])
            m = nn.functional.avg_pool2d(m[:, :, :, 14:140], 2)
            m += torch.randn(len(m), 1, 1, 1) * 0.09
            logits = net(m).flatten()
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, torch.arange(2 * n).ge(n).float()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


def predict(net, a):
    with torch.no_grad():
        if not len(a):
            return np.empty(0)
        return (
            net(
                torch.nn.functional.avg_pool2d(
                    torch.from_numpy(a[:, :, 14:140].copy()).float()[:, None] / 128 - 1,
                    2,
                )
            )
            .numpy()
            .ravel()
        )


def measures(net, a, ref):
    valid = correlation(a, ref) >= 0.6
    h = a[:, 8:57, 102:124].astype("f")
    valid &= h.mean((1, 2)) >= 115
    wide = (
        np.minimum((h[:, :10] > 145).mean((1, 2)), (h[:, -10:] > 145).mean((1, 2)))
        >= 0.15
    )
    scores = predict(net, a)
    scores[~valid] = -np.inf
    return scores, wide


def draw(shape, p, d):
    mask = np.zeros(shape, "B")
    corners = (
        p
        + np.array([[80], [112], [112], [80]]) * d
        + np.array([[-23], [-23], [23], [23]]) * d[::-1] * [1, -1]
    )
    cv.fillConvexPoly(mask, np.rint(corners).astype("i"), 1)
    return mask > 0


@dataclass
class Terminal:
    net: object
    ref: np.ndarray
    size: int
    radius: int
    limit: float
    names = ("terminal_raw", "terminal_wide")

    @classmethod
    def learn(cls, rod, train, val, seed):
        if rod is None or not len(val):
            return None
        sizes = modes([proposals(im) for im in train[::8]])
        if len(sizes) != 2:
            return None
        bank = examples(train[::3], sizes)
        if len(bank) < 16:
            return None
        ref = bank.mean(0).astype("B")
        bank = bank[correlation(bank, ref) > 0.6]
        if len(bank) < 16:
            return None

        def pool(images):
            return np.concatenate([candidates(im, sizes[0])[0] for im in images])

        tr = pool(train[::3])
        hold = pool(val)
        if not len(tr) or not len(hold):
            return None
        net = fit(tr, bank, seed)
        limit = max(0.0, *(float(measures(net, b, ref)[0].max()) for b in (tr, hold)))
        return cls(net, ref, sizes[0], rod.radius, limit)

    def options(self, im, prior):
        if prior.sum() > self.radius**2:
            return [prior, prior]
        a, p, d = candidates(im, self.size)
        if not len(a):
            return [prior, prior]
        scores, wide = measures(self.net, a, self.ref)
        out = []
        for allowed in (scores > self.limit, (scores > self.limit) & wide):
            j = np.where(allowed, scores, -np.inf).argmax()
            out.append(draw(prior.shape, p[j], d[j]) if allowed[j] else prior)
        return out
