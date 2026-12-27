"""Estimate available space and residual object sizes around recurring moving motifs."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def gray(im):
    return cv.cvtColor(im, cv.COLOR_BGR2GRAY)


def bounds(profile, points):
    lo, hi = np.quantile(points, [0.01, 0.99])
    delta = np.abs(np.diff(profile))
    a, b = int(lo), int(hi)
    return (
        int(np.flatnonzero(delta[:a] >= delta[:a].max() * 0.6)[-1] + 1) if a > 0 else 0,
        int(np.flatnonzero(delta[b:] >= delta[b:].max() * 0.6)[0] + b + 1)
        if b < len(delta)
        else len(profile),
    )


class MotifSpace:
    def __init__(self, search, train):
        self.search = search
        pts = np.vstack([search.locate(im)[:-1, :2] for im in train])
        self.radius = round(search.outer * max(train[0].shape[:2]) / 192)
        avg = np.stack([gray(im) for im in train]).mean(0).astype("f")
        self.avg = avg
        self.area = np.zeros_like(avg, bool)
        x0, x1 = bounds(avg.mean(0), pts[:, 0])
        y0, y1 = bounds(avg.mean(1), pts[:, 1])
        self.area[y0:y1, x0:x1] = True
        data = np.stack(
            [cv.subtract(gray(im), avg.astype("uint8"))[::6, ::6] for im in train]
        )
        self.cut = cv.threshold(data[:, self.area[::6, ::6]], 0, 1, cv.THRESH_OTSU)[0]

    def extract(self, im):
        bright = np.uint8((gray(im).astype("f") - self.avg > self.cut) & self.area)
        size = 2 * max(1, self.radius // 5) + 1
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))
        occupied = cv.morphologyEx(bright, cv.MORPH_CLOSE, kernel)
        rest = occupied.copy()
        margin = self.radius
        rest[
            cv.erode(self.area.astype("uint8"), np.ones((2 * margin + 1,) * 2, "uint8"))
            == 0
        ] = 0
        for x, y, _ in self.search.locate(im)[:-1]:
            cv.circle(rest, (round(x), round(y)), round(self.radius * 1.5), 0, -1)
        pieces = []
        g = gray(im)
        for c in cv.findContours(rest, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
            area = cv.contourArea(c)
            if area < self.radius**2 * 0.1:
                continue
            center, (w, h), angle = cv.minAreaRect(c)
            if min(w, h) < 1:
                continue
            theta = np.deg2rad(angle + (90 if h > w else 0))
            axis = np.array([np.cos(theta), np.sin(theta)])
            length, width = max(w, h), min(w, h)
            x, y, a, b = cv.boundingRect(c)
            selected = np.zeros((b, a), "uint8")
            cv.drawContours(selected, [c], 0, 1, -1, offset=(-x, -y))
            yy, xx = np.nonzero(selected)
            pts = np.stack([xx + x, yy + y], 1) - center
            proj = pts @ axis
            if (proj > length / 4).sum() > (proj < -length / 4).sum():
                axis = -axis
            values = g[yy + y, xx + x]
            features = [
                area / (length * width),
                width / self.radius,
                area / length / self.radius,
                values.mean() / 255,
                values.std() / 128,
                np.percentile(values, 95) / 255,
            ]
            pieces.append((area, length, width, np.array(center), axis, features))
        return self.area & ~occupied.astype(bool), sorted(pieces, key=lambda p: -p[0])

    def fit(self, train, seed):
        examples = [self.extract(im)[1] for im in train]
        areas = np.array(
            [[p[0] for p in row[:8]] + [0.0] * (8 - len(row[:8])) for row in examples]
        )
        middle = np.median(areas, 0)
        # A rank occupied by intermittent reflections has high relative dispersion.
        q1, q3 = np.quantile(areas, [0.25, 0.75], axis=0)
        stable = np.logical_and.accumulate((q3 - q1) < middle)
        gap = np.where(
            stable[:-1] & (middle[:-1] > self.radius**2),
            middle[:-1] / np.maximum(middle[1:], 1),
            0,
        )
        self.count = int(gap.argmax() + 1)
        if gap.max() < 2:
            return False
        groups = [row[: self.count] for row in examples if len(row) >= self.count]
        self.lengths = np.median([sorted(p[1] for p in row) for row in groups], 0)
        self.width = float(np.median([p[0] / p[1] for row in groups for p in row]))
        positives = [p[-1] for row in groups for p in row]
        negatives = [p[-1] for row in examples for p in row[self.count :]]
        if not negatives:
            return False
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.net = nn.Sequential(nn.Linear(6, 24), nn.SiLU(), nn.Linear(24, 1))
            opt = torch.optim.AdamW(self.net.parameters(), lr=0.02)
            pools = [
                torch.tensor(np.array(x), dtype=torch.float32)
                for x in (negatives, positives)
            ]
            target = torch.arange(2, dtype=torch.float32).repeat_interleave(128)
            for _ in range(500):
                x = torch.cat(
                    [pool[torch.randint(len(pool), (128,))] for pool in pools]
                )
                loss = nn.functional.binary_cross_entropy_with_logits(
                    self.net(x).flatten(), target
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        return True

    @torch.no_grad()
    def options(self, im):
        free, parts = self.extract(im)
        result = {"free": free, "area": self.area}
        if len(parts) < self.count:
            return result
        score = self.net(
            torch.tensor(np.array([p[-1] for p in parts]), dtype=torch.float32)
        ).flatten()
        for key, group in [
            ("size", parts),
            ("learned", [p for p, s in zip(parts, score, strict=True) if s > 0]),
        ]:
            if len(group) < self.count:
                continue
            selected = sorted(group[: self.count], key=lambda p: p[1])
            mask = np.zeros(free.shape, "uint8")
            for p, expected in zip(selected, self.lengths, strict=True):
                _, length, _, center, axis, _ = p
                if length < expected - self.width:
                    extension(mask, center, axis, length, expected, self.width)
            if mask.any():
                result[key] = mask > 0
            if key == "learned":
                targets = match_lengths(
                    [p[1] for p in selected], self.lengths, self.width
                )
                local = np.zeros_like(mask)
                for p, expected in zip(selected, targets, strict=True):
                    _, length, _, center, axis, _ = p
                    if length < expected - self.width:
                        extension(local, center, axis, length, expected, self.width)
                if local.any():
                    result["matched"] = local > 0
        return result


def extension(mask, center, axis, length, expected, width):
    start = center + axis * length / 2
    end = start + axis * (expected - length)
    offset = axis[::-1] * [-1, 1] * width / 2
    points = np.array([start - offset, start + offset, end + offset, end - offset])
    cv.fillConvexPoly(mask, np.rint(points).astype("int32"), 1)


def match_lengths(lengths, expected, width):
    """Keep intact lengths paired. Equivalent observations share possible endpoints."""
    from scipy.optimize import linear_sum_assignment

    observed = np.array(lengths)
    diff = np.abs(observed[:, None] - expected[None, :])
    # First maximize the number of intact matches, then minimize distance.
    cost = diff / (1 + diff.sum()) + (diff > width)
    targets = expected[linear_sum_assignment(cost)[1]]
    return np.array(
        [targets[abs(observed - length) <= width].max() for length in observed]
    )


class SpaceInspector:
    def __init__(self, prior, partition, model):
        self.prior = prior
        self.partition = partition
        self.model = model

    @classmethod
    def learn(cls, prior, partition, train, seed):
        if partition is None:
            return cls(prior, None, None)
        model = MotifSpace(partition.search, train)
        return cls(prior, partition, model if model.fit(train, seed) else None)

    def predict(self, im):
        mask = self.prior.predict(im)
        if self.model is None or mask.sum() <= self.model.area.sum() / 2:
            return mask
        signals = self.partition.masks(im)
        options = self.model.options(im)
        if "short" in signals or "layout_confident" in signals:
            return options["free"]
        return options.get("matched", options["free"])
