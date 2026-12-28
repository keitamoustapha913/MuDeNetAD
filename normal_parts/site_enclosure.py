"""Learn the accessible area of a moving inventory from healthy part locations."""

import cv2 as cv
import numpy as np
import torch
from scipy.spatial.distance import cdist

from . import extent_dense, extent_mass
from .peak_set import analyze, gradient, scan
from .radial import profiles


def frame(im):
    x = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    outside = np.r_[x[:5].ravel(), x[-5:].ravel(), x[:, :5].ravel(), x[:, -5:].ravel()]
    median = np.median(outside)
    cut = median + 6 * np.median(abs(outside.astype("f") - median))
    bw = (cv.blur(x, (5, 5)) > cut).astype("B")
    contours = cv.findContours(bw, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return None
    box = cv.boxPoints(cv.minAreaRect(max(contours, key=cv.contourArea)))
    delta = box - box.mean(0)
    corners = box[np.argsort(np.arctan2(delta[:, 1], delta[:, 0]))]
    edges = corners[[1, 3]] - corners[0]
    size = np.linalg.norm(edges, axis=1)
    if size.min() < 1:
        return None
    return corners[0], edges / size[:, None], size


def bounds(frames, centers, radius):
    ranges = []
    for (origin, axes, size), points in zip(frames, centers, strict=True):
        local = (points - origin) @ axes.T
        ranges.append(np.stack([local.min(0), size - local.max(0)]))
    margins = np.min(ranges, 0)
    return np.where(margins > 3 * radius, margins - radius, 0)


def enclosure(shape, geometry, margins):
    origin, axes, size = geometry
    lo, hi = margins[0], size - margins[1]
    if (hi <= lo).any():
        return None
    corners = np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]])
    out = np.zeros(shape, "B")
    cv.fillConvexPoly(out, np.rint(origin + corners @ axes).astype("i"), 1)
    return out.astype(bool)


def occupied(shape, pop, peaks, record, span):
    out = np.zeros(shape, "B")
    for score, x, y in peaks[: pop.count]:
        if score > pop.cutoff:
            cv.circle(out, (round(x), round(y)), 2 * pop.radius, 1, -1)
    scores, lengths, grids = record
    sizes = span.limits[0]
    for score, length, grid in zip(scores[:2], lengths[:2], grids[:2], strict=True):
        if score < span.weak:
            continue
        pattern = span.dense[-1][abs(sizes - length).argmin()]
        for contour in cv.findContours(
            pattern, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
        )[0]:
            u, v = contour[:, 0].T
            cv.fillPoly(out, [np.int32(np.rint(grid[v, u]))], 1)
    return out.astype(bool)


def bins(im):
    b, g, r = cv.split(im.astype(np.int32) // 8)
    return b * 1024 + g * 32 + r


def surprise(im, hist):
    return cv.blur(np.maximum(0, 5 - np.log1p(hist[bins(im)])).astype("f"), (9, 9))


def ends(im, occupied_mask, region, radius):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    d = cv.absdiff(g, cv.blur(g, (7, 7)))
    occupied_mask = cv.dilate(occupied_mask.astype("B"), np.ones((13, 13), "B")) > 0
    interior = cv.erode(region.astype("B"), np.ones((31, 31), "B")) > 0
    z = (
        cv.blur(((d > 15) & (g > 75) & ~occupied_mask).astype("f"), (11, 11)) > 0.24
    ) & interior
    z = cv.morphologyEx(z.astype("B"), cv.MORPH_CLOSE, np.ones((9, 9), "B"))
    out = np.zeros(g.shape, "B")
    for c in cv.findContours(z, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        (x, y), (a, b), theta = cv.minAreaRect(c)
        if b > a:
            a, b = b, a
            theta += 90
        if a < 3 * radius or b < radius / 2 or a < 3 * b:
            continue
        angle = np.deg2rad(theta)
        for side in (-1, 1):
            center = np.array([x, y]) + side * (a / 2 + radius / 2) * np.array(
                [np.cos(angle), np.sin(angle)]
            )
            cv.circle(out, tuple(np.rint(center).astype(int)), radius, 1, -1)
    return out.astype(bool)


def amount(im, peaks, region, pop):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    mask = region.astype("B")
    for s, u, v in peaks[: pop.count]:
        if s > pop.cutoff:
            cv.circle(mask, (round(u), round(v)), round(2.6 * pop.radius), 0, -1)
    return int(((cv.absdiff(g, cv.blur(g, (7, 7))) > 10) & (mask > 0)).sum())


def samples(images, pop):
    return np.stack([scan(gradient(im), pop.radius, pop.count) for im in images])


def features(images, peaks, pop):
    return np.stack(
        [
            profiles(im, row[: pop.count], 2 * pop.radius)[0]
            for im, row in zip(images, peaks, strict=True)
        ]
    )


class Enclosure:
    names = (
        "envelope",
        "available",
        "recount",
        "texture_check",
        "rim_check",
        "unexplained",
        "rare_color",
    )

    @classmethod
    def learn(cls, inv, span, train, val, seed):
        if inv is None or span is None:
            return None
        pop = inv.pop
        frames = [frame(im) for im in train]
        if any(f is None for f in frames):
            return None
        sizes = np.stack([f[2] for f in frames])
        if (sizes.std(0) > 0.1 * sizes.mean(0)).any():
            return None
        peaks = samples(train, pop)
        bank = features(train, peaks, pop)
        valid = samples(val, pop)
        probes = features(val, valid, pop)
        net, count, accuracy = analyze(bank, probes, seed)
        if not 0 < count < pop.count or accuracy < 0.95:
            return None
        self = cls()
        self.margins = bounds(frames, peaks[:, :, 1:], 2 * pop.radius)
        self.net, self.count = net, count
        self.hist = np.sum(
            [np.bincount(bins(im).ravel(), minlength=32768) for im in train[::4]], 0
        )
        self.threshold = max(surprise(im, self.hist).max() for im in val)
        self.texture = min(
            amount(im, p, inv.region, pop) for im, p in zip(val, valid, strict=True)
        )
        self.bank = bank.reshape(-1, bank.shape[-1])
        self.distance = (
            cdist(probes.reshape(-1, bank.shape[-1]), self.bank).min(1).max()
        )
        self.breaks = np.quantile(
            [
                profiles(im, p, 2 * pop.radius)[1][:, 1]
                for im, p in zip(val, valid, strict=True)
            ],
            0.95,
        )
        self.inv, self.span = inv, span
        self.size = np.median(sizes, axis=0)
        return self

    @torch.no_grad()
    def review(self, im, prior, peaks, record, mass):
        span = self.span
        pop = self.inv.pop
        geometry = frame(im)
        if geometry is None or (abs(geometry[2] / self.size - 1) > 0.1).any():
            return [prior] * len(self.names)
        area = enclosure(prior.shape, geometry, self.margins)
        if area is None:
            return [prior] * len(self.names)
        whole = np.array_equal(prior, self.inv.region)
        taken = occupied(prior.shape, pop, peaks, record, span)
        free = area & ~taken
        vectors, quality = profiles(im, peaks[: pop.count], 2 * pop.radius)
        votes = self.net(torch.from_numpy(vectors))
        complete = (votes > 0).sum().item() == self.count and peaks[
            pop.count - 1, 0
        ] > pop.cutoff
        short = record[0][1] < span.weak
        low = mass < span.low
        corrected = free if whole else prior
        if whole and complete and not short and not low:
            corrected = extent_dense.outline(
                prior.shape, record, span.limits, span.dense[-1]
            )
        missing = short and amount(im, peaks, self.inv.region, pop) < self.texture
        texture = free if missing or (whole and not complete) else prior
        rim = texture
        if whole and complete and not missing:
            texture = extent_dense.outline(
                prior.shape, record, span.limits, span.dense[-1]
            )
            unusual = (cdist(vectors, self.bank).min(1) > self.distance) | (
                quality[:, 1] > self.breaks
            )
            rim = texture.astype("B")
            for _, u, v in peaks[: pop.count][unusual]:
                cv.circle(rim, (round(u), round(v)), 2 * pop.radius, 1, -1)
            rim = rim.astype(bool)
        local = rim
        if short and not missing and (not whole or complete):
            tips = ends(im, taken, self.inv.region, 2 * pop.radius)
            if tips.any():
                local = tips
        if missing and not whole and record[0][1] >= 0:
            local = prior
        rarity = surprise(im, self.hist)
        color = local
        if rarity.max() > self.threshold:
            candidate = rarity > self.threshold / 2
            color = candidate if whole else local | candidate
        return [
            area if whole else prior,
            free if whole else prior,
            corrected,
            texture,
            rim,
            local,
            color,
        ]

    def options(self, im, prior):
        record = extent_dense.observe(im, self.span.dense)
        return self.review(
            im,
            prior,
            scan(gradient(im), self.inv.pop.radius, self.inv.pop.count),
            record,
            extent_mass.mass(self.span.material, im),
        )
