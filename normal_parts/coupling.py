"""Learn occupied contact appearance from the visible span between paired supports."""

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .bridge import Bridge, ends, measure
from .inlay import align, templates

MODES = ("appearance", "geometry", "joint")


def observe(b, ts, image):
    pairs = align(b, ts, image)
    if len(pairs) != 2:
        return None
    im = b.orient(image)
    boxes = ends(im, b.cut)
    if len(boxes) != 2:
        return None
    result = measure(im, boxes, b.cut)
    if result is None or not result[0].any():
        return None
    return pairs, result[2], result[1]


def crops(b, item):
    pairs, _, pts = item
    out = []
    for j, (p, mat) in enumerate(pairs):
        pad = round(b.width)
        h = len(p) - 2 * pad
        k = np.abs(b.heights - h).argmin()
        centers = np.rint(pad + b.pairs[k].mean(1) * h).astype(int)
        w = p.shape[1] - 2 * pad
        r = round(b.pitch * 0.36)
        a = np.stack([p[y - r : y + r, w - b.depth : w - pad] for y in centers])
        z = (
            np.stack(
                [cv.resize(v, (12, 4), interpolation=cv.INTER_AREA) for v in a]
            ).astype("f")
            / 128
            - 1
        )
        row = mat[0 if b.axis else 1]
        pos = 0 if pts is None else (pts[j] - row[2] - row[0] * w) / row[1]
        out.append((z, abs(centers - pos).argmin(), a, centers, w))
    return out


def footprint(a, y):
    delta = np.linalg.norm(a[y].std(0) - a[~y].std(0), axis=2)
    _, binary = cv.threshold(
        cv.normalize(delta, None, 0, 255, cv.NORM_MINMAX, cv.CV_8U),
        0,
        1,
        cv.THRESH_OTSU,
    )
    _, labels, stats, _ = cv.connectedComponentsWithStats(binary)
    if len(stats) < 2:
        return None
    return labels == 1 + stats[1:, 4].argmax()


def fit(b, items, seed):
    rows = [crops(b, v) for v in items if v is not None and v[2] is not None]
    a = [
        (z, np.arange(len(z)) == i, raw)
        for row in rows
        for z, i, raw, _, _ in row
        if row[0][1] == row[1][1]
    ]
    if not a:
        return None, None
    labels = np.concatenate([y for _, y, _ in a])
    if labels.all():
        return None, None
    window = footprint(np.concatenate([raw for _, _, raw in a]), labels)
    x = torch.from_numpy(np.concatenate([v for v, _, _ in a])).flatten(1)
    y = torch.tensor(labels, dtype=torch.float32)
    torch.manual_seed(seed)
    net = torch.nn.Sequential(
        torch.nn.Linear(x.size(1), 32), torch.nn.SiLU(), torch.nn.Linear(32, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(500):
        idx = torch.randint(len(x), (128,))
        loss = F.binary_cross_entropy_with_logits(net(x[idx])[:, 0], y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), window


def probe(b, im, p, mat, c, w):
    pad = round(b.width)
    m = mat.copy()
    m[:, 2] += m[:, 0] * (w - pad * 3) - m[:, 1] * pad * 4
    view = cv.warpAffine(
        im,
        m,
        (round(b.gap * 0.6), len(p) + 8 * pad),
        flags=cv.WARP_INVERSE_MAP | cv.INTER_LINEAR,
    )
    d = view.astype("f") - c
    intensity = d.mean(2)
    near = (
        np.linalg.norm(d - intensity[:, :, None], axis=2)
        < np.linalg.norm(c - c.mean()) * 0.55
    ) & (abs(intensity) < 80)
    bw = cv.morphologyEx(np.uint8(near), cv.MORPH_OPEN, np.ones((3, 3), "B"))
    n, labels, stats, _ = cv.connectedComponentsWithStats(bw)
    if n == 1:
        return None
    idx = stats[1:, 4].argmax() + 1
    x = int(stats[idx, 0])
    start = np.median(np.where(labels[:, x : x + pad] == idx)[0]) - pad * 4
    return x - pad * 3, round(start), labels == idx, m


def outline(b, shape, window, mat, w, center, trace):
    gap, start, wire, m = trace
    pad = round(b.width)
    y, x = np.where(window)
    mask = np.zeros(shape, "uint8")
    points = mat @ np.stack(
        [x + w - b.depth, y + center - len(window) // 2, np.ones_like(x)]
    )
    xx, yy = np.rint(points).astype(int)
    inside = (xx >= 0) & (xx < shape[1]) & (yy >= 0) & (yy < shape[0])
    mask[yy[inside], xx[inside]] = 1
    local = np.zeros(wire.shape, "uint8")
    shifted = abs(start - center) > b.pitch / 2
    reach = round(b.pitch * 1.5) if shifted else max(0, gap) + pad // 4
    if shifted:
        local[wire] = 1
    a = 3 * pad
    r = pad // 2
    u, v = center + 4 * pad, start + 4 * pad
    cv.fillConvexPoly(
        local,
        np.int32([[a, u - r], [a, u + r], [a + reach, v + r], [a + reach, v - r]]),
        1,
    )
    return (mask | cv.warpAffine(local, m, shape[::-1], flags=cv.INTER_NEAREST)).astype(
        bool
    )


def select(values, limits, mode):
    gap, offset, vacancy = values
    long = gap > limits[0]
    shifted = offset > limits[1]
    if mode == "geometry":
        return long or shifted
    if mode == "appearance":
        return vacancy > 0
    if mode != "joint":
        raise ValueError(mode)
    return (long or shifted) and (vacancy > 0 or offset > 2 * limits[1])


class Coupling:
    @classmethod
    def learn(cls, train, val, seed):
        b = Bridge.learn(train, val, seed)
        if b is None:
            return None
        self = cls()
        self.b = b
        self.ts = templates(b, train)
        with torch.random.fork_rng(devices=[]):
            self.net, self.window = fit(
                b, (observe(b, self.ts, im) for im in train), seed
            )
        if self.window is None:
            return None
        scores = [v[:2] for im in val for v, _ in self.options(im)]
        if not scores:
            return None
        self.limits = np.max(scores, axis=0).tolist()
        return self

    @torch.no_grad()
    def options(self, im):
        b = self.b
        item = observe(b, self.ts, im)
        if item is None:
            return []
        pairs, c, _ = item
        rows = crops(b, item)
        logits = [
            self.net(torch.from_numpy(row[0]).flatten(1))[:, 0].numpy() for row in rows
        ]
        out = []
        for j, (p, mat) in enumerate(pairs):
            other = logits[1 - j]
            if other.max() <= 0 or len(other) != len(logits[j]):
                continue
            idx = int(other.argmax())
            centers, w = rows[j][-2:]
            trace = probe(b, im, p, mat, c, w)
            if trace is None:
                continue
            gap, start = trace[:2]
            values = [
                max(gap, 0),
                int(min(abs(start - centers))),
                -float(logits[j][idx]),
            ]
            out.append(
                (
                    values,
                    outline(
                        b, im.shape[:2], self.window, mat, w, int(centers[idx]), trace
                    ),
                )
            )
        return out

    def predict(self, im, prior):
        if prior.any():
            return prior
        out = prior.copy()
        for v, mask in self.options(im):
            if select(v, self.limits, "joint"):
                out |= mask
        return out
