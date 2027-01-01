"""Find surplus elongated parts even when touching objects merge into one contour.

Rows hold score, length group, center x and y, and angle in degrees.
"""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import extent_dense as ed
from . import extent_sets as ext
from . import length_completion as lc
from .shared_amount import TextureAmount, features, mass


def oriented(im, start, end, size, span):
    u = end - start
    u = u / np.linalg.norm(u)
    v = u[::-1] * [1, -1]
    step = span / 5
    h = round(size / step / 2) + 2
    y, x = np.mgrid[-6:7, -h : h + 1]
    grid = (start + end) / 2 + (u * x[..., None] + v * y[..., None]) * step
    return cv.remap(
        cv.cvtColor(im, cv.COLOR_BGR2GRAY), grid.astype("f"), None, cv.INTER_LINEAR
    )


def template(pairs, sizes, span):
    return [
        np.mean([oriented(im, *p[i], d, span) for im, p in pairs], 0).astype("f")
        for i, d in enumerate(sizes)
    ]


def propose(im, templates, span, steps=24):
    scale = 5 / span
    src = cv.resize(
        cv.cvtColor(im, cv.COLOR_BGR2GRAY),
        None,
        fx=scale,
        fy=scale,
        interpolation=cv.INTER_AREA,
    ).astype("f")
    h, w = src.shape
    side = round(np.hypot(w, h))
    rows = []
    for angle in np.linspace(0, 180, steps, endpoint=False):
        M = cv.getRotationMatrix2D((w / 2, h / 2), angle, 1)
        M[:, 2] += [(side - w) / 2, (side - h) / 2]
        dst = cv.warpAffine(src, M, (side, side), borderValue=float(src.mean()))
        for j, t in enumerate(templates):
            for flip in range(2):
                a = cv.matchTemplate(
                    dst, t[:, ::-1] if flip else t, cv.TM_CCOEFF_NORMED
                )
                val = a.max()
                if val < 0.42:
                    continue
                ys, xs = np.where(
                    (a == cv.dilate(a, np.ones((7, 7), "B"))) & (a >= 0.42)
                )
                for y, x in zip(ys, xs):
                    pt = cv.invertAffineTransform(M) @ np.array(
                        [x + t.shape[1] // 2, y + t.shape[0] // 2, 1]
                    )
                    if not (0 < pt[0] < w and 0 < pt[1] < h):
                        continue
                    rows.append(
                        [a[y, x], j, *((pt + 0.5) / scale - 0.5), angle + 180 * flip]
                    )
    return np.array(sorted(rows, key=lambda a: -a[0])[:256]).reshape(-1, 5)


def patchrows(im, rows, sizes, span):
    if not len(rows):
        return np.empty((0, 13, 39), "f")
    t = np.deg2rad(rows[:, 4])
    u = np.stack([np.cos(t), np.sin(t)], 1)[:, None, None]
    v = u[..., ::-1] * [1, -1]
    y, x = np.mgrid[-6:7, -19:20]
    length = sizes[rows[:, 1].astype(int)]
    grid = (
        rows[:, None, None, 2:4]
        + v * y[..., None] * (span / 5)
        + u * x[..., None] * (length[:, None, None, None] / 32)
    )
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    return (
        cv.remap(g, grid.reshape(-1, 39, 2).astype("f"), None, cv.INTER_LINEAR)
        .reshape(len(rows), 13, 39)
        .astype("f")
        / 128
        - 1
    )


def candidates(im, temps, sizes, span):
    r = propose(im, temps, span)
    return r, patchrows(im, r, sizes, span)


def examples(pair, rows, sizes, span):
    c = pair.mean(1)
    d = pair[:, 1] - pair[:, 0]
    u = d / np.linalg.norm(d, axis=1)[:, None]
    t = np.deg2rad(rows[:, 4])
    v = np.stack([np.cos(t), np.sin(t)], 1)
    direction = (v[:, None] * u).sum(2)
    dist = np.linalg.norm(rows[:, None, 2:4] - c, axis=-1)
    same = rows[:, 1:2] == np.arange(len(sizes))
    pos = ((dist < 0.36 * span) & (direction > np.cos(np.deg2rad(6))) & same).any(1)
    return pos


@torch.random.fork_rng(devices=[])
def verifier(trset, seed):
    torch.manual_seed(seed)
    x, targets = [torch.tensor(np.concatenate(t)) for t in zip(*trset, strict=True)]
    pos = x[targets]
    neg = x[~targets]
    if not len(pos) or not len(neg):
        return None
    net = nn.Sequential(
        nn.Conv2d(1, 8, 3, 2, padding=1),
        nn.SiLU(),
        nn.Conv2d(8, 12, 3, 2, padding=1),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(480, 32),
        nn.SiLU(),
        nn.Linear(32, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(400):
        b = torch.cat(
            [pos[torch.randint(len(pos), (32,))], neg[torch.randint(len(neg), (128,))]]
        )[:, None]
        z = net(
            b * (torch.rand(len(b), 1, 1, 1) * 0.2 + 0.9) + 0.05 * torch.randn_like(b)
        ).flatten()
        loss = (
            nn.functional.softplus(-z[:32]).mean()
            + nn.functional.softplus(z[32:]).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def distinct(row, keep, sizes, span):
    def rect(r):
        return (
            (float(r[2]), float(r[3])),
            (float(sizes[int(r[1])]), float(span)),
            float(r[-1]),
        )

    for other in keep:
        _, poly = cv.rotatedRectangleIntersection(rect(row), rect(other))
        if poly is not None and cv.contourArea(poly) > 0.25 * span * min(
            sizes[int(row[1])], sizes[int(other[1])]
        ):
            return False
    return True


@torch.no_grad()
def rankset(item, net, sizes, span, limit):
    r, x = item
    if not len(r):
        return r
    z = net(torch.tensor(x)[:, None]).flatten().numpy() if net is not None else r[:, 0]
    keep = []
    for idx in np.argsort(-z):
        row = r[idx]
        if distinct(row, keep, sizes, span):
            keep.append([z[idx], *row[1:]])
            if len(keep) == limit:
                break
    return np.array(keep)


def refine(im, r, temps, span):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    out = []
    for j, temp in enumerate(temps):
        step = span / 5
        half = temp.shape[1] // 2
        y, x = np.mgrid[-5:6, -half : half + 1]
        p = temp[1:-1]
        delta = p - np.median(p)
        for row in r:
            along, across, dt = np.mgrid[-12:13, -2:3, -5:6].reshape(3, -1)
            t = np.deg2rad(row[4] + dt * 2)
            u = np.stack([np.cos(t), np.sin(t)], 1).astype("f")
            v = u[:, ::-1] * [1, -1]
            pts = (row[2:4] + (u * along[:, None] + v * across[:, None]) * step).astype(
                "f"
            )
            grid = pts[:, None, None] + step * (
                u[:, None, None] * x[..., None] + v[:, None, None] * y[..., None]
            )
            samples = cv.remap(
                gray, grid.reshape(-1, p.shape[1], 2).astype("f"), None, cv.INTER_LINEAR
            ).reshape(len(pts), *p.shape)
            a = samples.astype("f")
            a = a.clip(p.min(), p.max())
            body = ((a - a.mean((1, 2), keepdims=True)) * delta).mean((1, 2)) / (
                a.std((1, 2)).clip(1) * delta.std().clip(1e-6)
            )
            end = (
                a[:, 4:7, 3:5].mean((1, 2))
                + a[:, 4:7, -5:-3].mean((1, 2))
                - a[:, 4:7, :2].mean((1, 2))
                - a[:, 4:7, -2:].mean((1, 2))
            )
            score = body + end / (4 * max(np.ptp(p), 1e-6))
            i = score.argmax()
            out.append([score[i], j, *pts[i], row[4] + dt[i] * 2])
    return np.array(out).reshape(len(temps), len(r), -1)


def projectrows(r, temps, expected, span, shape):
    counts = np.bincount(r[:, 1].astype(int), minlength=len(temps))
    out = np.zeros(shape, "B")
    for _, j, cx, cy, angle in r:
        j = int(j)
        if counts[j] <= expected[j]:
            continue
        t = temps[j]
        floor = np.median(t[[0, -1]])
        m = np.zeros_like(t, "B")
        for col in range(2, t.shape[1] - 2):
            line = t[:, col]
            center = len(line) // 2
            level = floor + 0.2 * (line[center] - floor)
            lo = hi = center
            while lo > 1 and line[lo - 1] > level:
                lo -= 1
            while hi < len(line) - 2 and line[hi + 1] > level:
                hi += 1
            m[lo : hi + 1, col] = 1
        mat = cv.getRotationMatrix2D(
            (t.shape[1] // 2, t.shape[0] // 2), -float(angle), span / 5
        )
        mat[:, 2] += [cx - t.shape[1] // 2, cy - t.shape[0] // 2]
        out |= cv.warpAffine(m.astype("f"), mat, shape[::-1]) > 0.25
    return out > 0


def inventory(rows, sizes):
    counts = [
        np.bincount([j for j, _ in lc.groups(r, sizes)], minlength=len(sizes))
        for r in rows
    ]
    modes, freq = np.unique(counts, axis=0, return_counts=True)
    best = freq.argmax()
    if freq[best] <= len(rows) / 2 or not modes[best].all():
        return None
    return modes[best]


@dataclass
class Surplus:
    amount: TextureAmount
    limit: float
    sizes: np.ndarray
    temps: list
    expected: np.ndarray
    net: nn.Module
    control: bool = False

    @classmethod
    def learn(cls, train, valid, seed, control=False):
        amount = TextureAmount.learn(train, valid, seed)
        if amount is None:
            return None
        span = amount.span
        ims = train[::3]
        rows = [ext.proposals(im) for im in ims]
        sizes = lc.discover_sizes(rows)
        expected = inventory(rows, sizes)
        if expected is None:
            return None
        pairs = [(im, p) for im in ims if (p := ed.teachers(im, sizes)) is not None]
        if not pairs:
            return None
        temps = template(pairs, sizes, span)
        trset = []
        for im, pair in pairs:
            r, patch = candidates(im, temps, sizes, span)
            trset.append((patch, examples(pair, r, sizes, span)))
        net = verifier(trset, seed)
        if net is None:
            return None
        limit = max(mass(amount.net, features(im, span)) for im in valid)
        return cls(amount, limit, sizes, temps, expected, net, control)

    def options(self, image):
        span = self.amount.span
        high = mass(self.amount.net, features(image, span)) > self.limit
        if not high and not self.control:
            return
        item = candidates(image, self.temps, self.sizes, span)
        n = int(self.expected.sum()) + 1

        def draw(rows, adjust=True):
            if adjust:
                z = refine(image, rows, self.temps, span)
                rows = z[z[:, :, 0].argmax(0), np.arange(n)]
            return projectrows(rows, self.temps, self.expected, span, image.shape[:2])

        if self.control and high:
            raw = rankset(item, None, self.sizes, span, n)
            if len(raw) == n:
                yield "template", draw(raw)
        rows = rankset(item, self.net, self.sizes, span, n)
        if len(rows) < n:
            return
        confident = rows[-1, 0] > 0
        if not confident and not (self.control and high):
            return
        mask = draw(rows)
        if self.control:
            if high:
                yield "amount", mask
            if confident:
                yield "detector", mask
            if high and confident:
                yield "rough", draw(rows, False)
        if high and confident:
            yield "joint", mask


@dataclass
class SurplusReview:
    prior: object
    model: Surplus | None

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_roles import RolesReview

        return cls(
            RolesReview.learn(train, valid, seed), Surplus.learn(train, valid, seed)
        )

    def predict(self, image):
        if self.model is not None:
            for key, mask in self.model.options(image):
                if key == "joint":
                    return mask
        return self.prior.predict(image)
