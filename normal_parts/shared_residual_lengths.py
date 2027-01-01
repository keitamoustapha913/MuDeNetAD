"""Learn two recurring lengths from isolated regions and compare aligned profiles."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .shared_residual_sets import features


def observe(rest, image, points):
    x = features(image, points, rest.area, rest.k)
    gray = cv.resize(
        cv.cvtColor(image, cv.COLOR_BGR2GRAY), (160, 110), interpolation=cv.INTER_AREA
    )
    return gray, rest.fields(x)["neural"], x[:, :, 0].numpy()


def crop(im, c, a, w=64, h=20):
    m = cv.getRotationMatrix2D(tuple(c), a, 1)
    m[:, 2] += np.array([w / 2, h / 2]) - c
    return cv.warpAffine(im, m, (w, h))


def isolated(samples):
    for im, z, r in samples:
        n, labels, stats, _ = cv.connectedComponentsWithStats((z > 0.5).astype("B"))
        for j in range(1, n):
            if stats[j, 4] < 80:
                continue
            y, x = np.nonzero(labels == j)
            c, (w, h), a = cv.minAreaRect(np.stack([x, y], 1).astype("f"))
            if h > w:
                w, h, a = h, w, a + 90
            if round(h) >= 15 or w < 2 * h or round(w) > 56:
                continue
            patch = crop(im, c, a)
            texture = crop(r, c, a)
            if texture[:, :32].sum() < texture[:, 32:].sum():
                patch = patch[::-1, ::-1]
            yield round(w), patch


def templates(examples):
    # Score even lengths by nearby observations and suppress overlapping modes.
    lengths = np.array([w for w, _ in examples])
    scores = {w: int((abs(lengths - w) <= 2).sum()) for w in range(10, 57, 2)}
    peaks = []
    for w in sorted(
        scores, key=lambda w: (scores[w], (lengths == w).sum()), reverse=True
    ):
        if scores[w] < 8:
            break
        if all(abs(w - u) > 6 for u in peaks):
            peaks.append(w)
        if len(peaks) == 2:
            break
    if len(peaks) != 2:
        return []
    return [
        np.median([y for u, y in examples if abs(u - w) <= 3], axis=0).astype("f")[
            4:16, 28 - w // 2 : 36 + w // 2
        ]
        for w in sorted(peaks)
    ]


def scan(im, mask, ts, limit=2):
    cand = []
    for a in range(0, 180, 5):
        m = cv.getRotationMatrix2D((80, 55), a, 1)
        m[:, 2] += [16, 41]
        r = cv.warpAffine(im, m, (192, 192)).astype("f")
        inv = cv.invertAffineTransform(m)
        for j, t in enumerate(ts):
            for f, tt in enumerate((t, t[::-1, ::-1])):
                z = cv.matchTemplate(r, tt, cv.TM_CCOEFF_NORMED)
                for _ in range(3):
                    _, s, _, (x, y) = cv.minMaxLoc(z)
                    if s < 0.45:
                        break
                    c = inv @ np.array([x + t.shape[1] / 2, y + t.shape[0] / 2, 1])
                    cand.append((s, j, c, a + 180 * f))
                    z[max(y - 4, 0) : y + 5, max(x - 14, 0) : x + 15] = 0
    out = []
    for s, j, c, a in sorted(cand, key=lambda q: -q[0]):
        v = np.array([np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))])
        p = c + np.linspace(-0.4, 0.4, 9)[:, None] * ts[j].shape[1] * v
        if any(
            (np.linalg.norm(p[:, None] - q, axis=-1).min(1) < 5).sum() >= 3
            for *_, q in out
        ):
            continue
        yy, xx = np.rint(p).astype(int).T[::-1]
        if (
            xx.min() < 0
            or xx.max() >= 160
            or yy.min() < 0
            or yy.max() >= 110
            or mask[yy, xx].mean() < 0.65
        ):
            continue
        out.append((s, j, c, a, p))
        if len(out) == limit:
            break
    return out


def profile(im, z, d):
    _, _, c, a, _ = d
    x = crop(z, c, a, 80, 10)
    y = crop(im, c, a, 80, 10) / 255
    u = np.stack([x[3:7].mean(0), y[3:7].mean(0), x.mean(0), y.mean(0)])
    return np.stack([u, u[:, ::-1]])


def predict(net, x):
    return net(x.flatten(-2)).squeeze(-1).mean(-1).sigmoid()


@torch.random.fork_rng(devices=[])
def fit(x, y, seed, weight=10, steps=250, label_weight=None):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(320, 32), nn.SiLU(), nn.Linear(32, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        p = predict(net, x + torch.randn_like(x) * 0.05)
        loss = (
            F.binary_cross_entropy(p, y, weight=label_weight)
            + weight * ((p.sum(1) - 1) ** 2).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def pair(sample, ts):
    im, z, _ = sample
    return describe(sample, scan(im, z, ts))


def describe(sample, d):
    im, z, _ = sample
    if len(d) != 2:
        return None
    return (
        d,
        torch.tensor(np.stack([profile(im, z, v) for v in d]), dtype=torch.float32),
        torch.tensor([v[1] for v in d], dtype=torch.float32),
    )


@torch.no_grad()
def confidence(net, x, y):
    p = predict(net, x)
    return torch.where(y.bool(), p, 1 - p).amin(-1) * (y[..., 0] == y[..., 1])


def endpoints(shape, d, lengths):
    h, w = shape
    mask = np.zeros(shape, "B")
    gap = lengths[1] - lengths[0]
    for _, j, c, a, _ in d:
        v = np.array([np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))])
        # Center the disputed interval near the less textured end.
        offset = lengths[j] / 2 + (-gap / 2 if j else gap / 2 - 3)
        box = cv.boxPoints((tuple(c + v * offset), (float(gap), 6.0), float(a)))
        cv.fillConvexPoly(
            mask, ((box + 0.5) * [w / 160, h / 110]).round().astype("i"), 1
        )
    return mask > 0


class Lengths:
    methods = ("prior", "templates", "independent", "complete")

    def __init__(self, rest, images, centers, n, seed):
        self.rest = rest
        samples = [observe(rest, im, c) for im, c in zip(images, centers, strict=True)]
        self.ts = templates(list(isolated(samples[:n])))
        self.nets = {}
        if not self.ts:
            return
        self.lengths = [v.shape[1] - 8 for v in self.ts]
        pairs = [pair(sample, self.ts) for sample in samples]
        self.learn_pairs(pairs, n, seed)

    def learn_pairs(self, pairs, n, seed):
        self.counts = []
        for group in (pairs[:n], pairs[n:]):
            agreement = sum(
                int(p is not None and p[2].sum().item() == 1) for p in group
            )
            self.counts.append(agreement)
            if agreement < 0.7 * len(group):
                return
        x = torch.stack([p[1] for p in pairs if p is not None])
        y = torch.stack([p[2] for p in pairs if p is not None])
        train = sum(p is not None for p in pairs[:n])
        matches = [p[0] for p in pairs if p is not None]
        self.train_review(x, y, train, seed, matches)

    def train_review(self, x, y, train, seed, matches):
        for key, weight in [("independent", 0), ("complete", 10)]:
            net = fit(x[:train], y[:train], seed, weight)
            self.nets[key] = net, float(confidence(net, x, y).max())

    def summary(self):
        if not self.nets:
            return "no-stable-pair"
        return "lengths " + " ".join(map(str, self.lengths + self.counts))

    def options(self, image, points, prior):
        result = dict.fromkeys(self.methods, prior)
        if prior.any() or not self.nets:
            return result
        candidate = pair(observe(self.rest, image, points), self.ts)
        if candidate is None:
            return result
        d, x, y = candidate
        if y[0] != y[1]:
            return result
        mask = endpoints(prior.shape, d, self.lengths)
        result["templates"] = mask
        for key in self.accepted(d, x, y):
            result[key] = mask
        return result

    def accepted(self, d, x, y):
        return [key for key, (net, t) in self.nets.items() if confidence(net, x, y) > t]
