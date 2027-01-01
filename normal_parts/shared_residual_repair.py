"""Recover partial compact components and segment unusual local color."""

import cv2 as cv
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch import nn
from torch.nn import functional as F


def encode(im, k=14):
    v = (
        cv.resize(
            cv.cvtColor(im, cv.COLOR_BGR2GRAY), (160, 110), interpolation=cv.INTER_AREA
        ).astype("f")
        / 255
    )
    dx = cv.Sobel(v, cv.CV_32F, 1, 0)
    dy = cv.Sobel(v, cv.CV_32F, 0, 1)
    mag = np.maximum(0.02, np.hypot(dx, dy))
    return np.stack(
        [
            (v - cv.blur(v, (k, k))) * 3,
            mag**0.5,
            (dx * dx - dy * dy) / mag**1.5,
            2 * dx * dy / mag**1.5,
        ],
        axis=0,
    )


def crops(x, c, k=14):
    return torch.tensor(
        np.stack(
            [
                np.stack(
                    [cv.getRectSubPix(v, (k, k), tuple(p[::-1])) for v in im.numpy()]
                )
                for im, pts in zip(x, c)
                for p in pts
            ]
        )
    )


def proposals(x, c, net, k=14, num=8):
    with torch.no_grad():
        zs = []
        for t in x.split(12):
            z = net(t)[:, 0]
            zs.append(z.masked_fill(F.max_pool2d(z[:, None], 7, 1, 3)[:, 0] != z, -1e3))
        z = torch.cat(zs)
        y, u = torch.meshgrid(
            torch.arange(z.shape[1]), torch.arange(z.shape[2]), indexing="ij"
        )

        for a in range(c.shape[1]):
            yy, xx = torch.tensor(c[:, a], dtype=torch.float).T
            z[
                (
                    (y[None] + (k - 1) / 2 - yy[:, None, None]) ** 2
                    + (u[None] + (k - 1) / 2 - xx[:, None, None]) ** 2
                )
                < (k * 0.72) ** 2
            ] = -1e3
        s, i = z.flatten(1).topk(num)
        return s, torch.stack([i // z.shape[2], i % z.shape[2]], -1).numpy() + (
            k - 1
        ) / 2


@torch.random.fork_rng(devices=[])
def fit(x, c, seed, k=14, cut=0.9, steps=200):
    torch.manual_seed(seed)
    pos = crops(x, c, k)
    net = nn.Sequential(nn.Conv2d(x.shape[1], 16, k), nn.SiLU(), nn.Conv2d(16, 1, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    y, u = torch.meshgrid(
        torch.linspace(-1, 1, k), torch.linspace(-1, 1, k), indexing="ij"
    )
    history = []
    for epoch in range(3):
        _, pts = proposals(x, c, net, k)
        history.append(crops(x, pts, k))
        bg = torch.cat(history)
        for step in range(steps):
            a = pos[torch.randint(len(pos), (64,))].rot90(step % 4, (-1, -2))
            if step % 2:
                a[:, 2:] *= -1
            b = bg[torch.randint(len(bg), (64,))]
            theta = torch.rand(64, 1, 1) * 6.283
            mask = (
                y * theta.cos() + u * theta.sin() > 1.4 - torch.rand_like(theta) * 1.6
            ) * (torch.rand_like(theta) < cut)
            a = torch.where(mask[:, None], b, a * torch.rand(64, 1, 1, 1).add(0.45))
            batch = torch.cat([a, b])
            z = net(batch + torch.randn_like(batch) * 0.05).flatten()
            loss = F.softplus(-z[:64]).mean() + F.softplus(z[64:]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def palette(images):
    seen = np.zeros((64, 64, 64), bool)
    for im in images:
        seen[tuple((im // 4).transpose(2, 0, 1))] = True
    return distance_transform_edt(~seen).astype("f")


def regions(im, table):
    distance = table[tuple((im // 4).transpose(2, 0, 1))]
    field = cv.blur(distance, (5, 5))
    n, labels = cv.connectedComponents((field > 0.25).astype("B"))
    mass = np.bincount(labels.ravel(), field.ravel(), minlength=n)
    mass[0] = 0
    return labels, mass


def calibrate(images, n):
    table = palette(images[:n])
    cutoff = max(regions(im, table)[1].max() for im in images[n:])
    # Two held-out training halves supply additional healthy extremes.
    for a, b in [
        (images[: n // 2], images[n // 2 : n]),
        (images[n // 2 : n], images[: n // 2]),
    ]:
        other = palette(a)
        cutoff = max(cutoff, max(regions(im, other)[1].max() for im in b))
    return table, cutoff


def centers(points):
    return (points + 0.5) * [110 / 96, 160 / 128] - 0.5


def gradient(im):
    x = (
        cv.resize(
            cv.cvtColor(im, cv.COLOR_BGR2GRAY), (320, 220), interpolation=cv.INTER_AREA
        ).astype("f")
        / 255
    )
    dx = cv.Sobel(x, cv.CV_32F, 1, 0)
    dy = cv.Sobel(x, cv.CV_32F, 0, 1)
    return (
        np.stack([dx * dx - dy * dy, 2 * dx * dy], axis=2)
        / np.maximum(0.05, np.hypot(dx, dy))[:, :, None] ** 1.5
    )


def references(images, c):
    patches = []
    edges = []
    for im, points in zip(images, c, strict=True):
        field = gradient(im)
        g = cv.resize(cv.cvtColor(im, cv.COLOR_BGR2GRAY), (640, 440))
        for pt in points:
            center = tuple(((pt + 0.5) * 4 - 0.5)[::-1])
            patches.append(cv.getRectSubPix(g, (56, 56), center))
            half = tuple(((pt + 0.5) * 2 - 0.5)[::-1])
            edges.append(
                np.stack(
                    [
                        cv.getRectSubPix(field[:, :, j], (28, 28), half)
                        for j in range(2)
                    ],
                    -1,
                )
            )
    ref = np.median(patches, axis=0).astype("B")
    level, mask = cv.threshold(ref, 0, 1, cv.THRESH_OTSU)
    return np.mean(edges, axis=0), level, mask.astype(bool)


def localize(im, point, reference):
    template, level, silhouette = reference
    z = cv.matchTemplate(gradient(im), template, cv.TM_CCORR_NORMED)
    y, x = np.rint((point + 0.5) * 2 - 14).astype(int)
    a, b = max(0, x - 4), max(0, y - 4)
    _, _, _, (u, v) = cv.minMaxLoc(z[b : y + 5, a : x + 5])
    x, y = 2 * (a + u), 2 * (b + v)
    g = cv.resize(cv.cvtColor(im, cv.COLOR_BGR2GRAY), (640, 440))
    mask = np.zeros_like(g)
    mask[y : y + 56, x : x + 56] = silhouette & (g[y : y + 56, x : x + 56] < level)
    return cv.resize(mask, im.shape[1::-1], interpolation=cv.INTER_NEAREST) > 0


class Repair:
    def __init__(self, rest, images, points, n, seed, minimum):
        self.rest = rest
        self.minimum = minimum
        c = centers(points)
        self.lower = c[:n].min((0, 1))
        self.upper = c[:n].max((0, 1))
        self.ref = references(images[:n], c[:n])
        self.table, self.cutoff = calibrate(images, n)
        x = torch.from_numpy(np.stack([encode(im) for im in images]))
        self.models = {}
        for key, cut in [("intact", 0.0), ("partial", 0.9)]:
            net = fit(x[:n], c[:n], seed, cut=cut)
            scores, _ = proposals(x, c, net)
            self.models[key] = (net, float(np.quantile(scores[:, 0].numpy(), 0.99)))

    def options(self, image, points, score, prior, base):
        result = dict.fromkeys(("intact", "partial", "color", "complete"), base)
        result["prior"] = prior
        result["baseline"] = base
        labels, mass = regions(image, self.table)
        color = (mass > self.cutoff)[labels]
        if not base.any():
            result["color"] = result["complete"] = color
        if score >= self.minimum or not base.any():
            return result
        # A separate shortage of unaccounted material still warrants a broad alert.
        if self.rest.options(image, points, np.zeros_like(base))["complete"].any():
            return result
        x = torch.from_numpy(encode(image))[None]
        for key, (net, t) in self.models.items():
            s, coords = proposals(x, centers(points[None, :-1]), net)
            for value, point in zip(s[0], coords[0], strict=True):
                if value <= t:
                    break
                if np.any(point < self.lower) or np.any(point > self.upper):
                    continue
                patch = localize(image, point, self.ref)
                if patch.any():
                    result[key] = patch
                    if key == "partial":
                        result["complete"] = patch | color
                    break
        return result
