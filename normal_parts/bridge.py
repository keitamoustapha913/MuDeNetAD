"""Discover separated repeated supports and the appearance of the span between them."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .constellation import chroma
from .discovery import feature_modes
from .reciprocal import discover_axis


def ends(im, cut, response=chroma):
    color = response(im)
    width = round(min(im.shape[:2]) ** 0.5)
    kernel = np.ones((width, width), "uint8")
    mask = cv.morphologyEx(np.uint8(color > cut), cv.MORPH_OPEN, kernel)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)
    _, _, stats, _ = cv.connectedComponentsWithStats(mask)
    return sorted([tuple(map(int, s[:4])) for s in stats[1:] if s[-1] > width**2])


def discover(train, seed=42, response=chroma):
    axis = discover_axis(train, int(seed), response)
    if axis is None:
        return None
    sample = train[:: max(1, len(train) // 48)]
    cut = cv.threshold(
        np.vstack([response(im)[::6, ::6] for im in sample]), 0, 1, cv.THRESH_OTSU
    )[0]
    return cut, axis


def span(im, lo, hi, cut, response=chroma):
    c = response(im[:, lo:hi])
    bw = cv.morphologyEx(np.uint8(c > cut / 2), cv.MORPH_OPEN, np.ones((3, 3), "uint8"))
    _, labels, stats, _ = cv.connectedComponentsWithStats(bw)
    allowed = np.flatnonzero(stats[1:, 2] > (hi - lo) / 2) + 1
    mask = np.isin(labels, allowed)
    return mask


def endpoints(mask, width):
    edges = (mask[:, :width], mask[:, -width:])
    if not all(e.any() for e in edges):
        return None
    return np.array([np.median(np.nonzero(a)[0]) for a in edges])


def measure(im, boxes, cut, response=chroma):
    (x, _y, w, _h), (u, _v, _b, _d) = boxes
    left = x + w
    right = u
    if right <= left:
        return None
    mask = span(im, left, right, cut, response)
    length = right - left
    points = endpoints(mask, max(1, length // 24))
    color = np.median(im[:, left:right][mask], 0) if mask.any() else np.zeros(3)
    return mask, points, color


def fit_colors(colors, labels, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.tensor(colors, dtype=torch.float32) / 127.5 - 1
        y = torch.tensor(labels, dtype=torch.long)
        net = nn.Sequential(
            nn.Linear(3, 24), nn.SiLU(), nn.Linear(24, int(y.max()) + 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.025)
        for _ in range(160):
            loss = nn.functional.cross_entropy(net(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def polygon(mask, x0, x1, y0, y1, half):
    pts = np.array([[x0, y0 - half], [x1, y1 - half], [x1, y1 + half], [x0, y0 + half]])
    cv.fillConvexPoly(mask, np.rint(pts).astype("int32"), 1)


def box_at(mask, x, y, w, h):
    polygon(mask, x - w / 2, x + w / 2, y, y, h / 2)


def correspondence(points, seed):
    """Cluster paired normal positions. Either side can identify the shared class."""
    labels = feature_modes(points, seed)
    if len(np.unique(labels)) < 2:
        return None
    centers = np.stack(
        [np.median(points[labels == j], axis=0) for j in np.unique(labels)]
    )
    classes = np.abs(points[:, None, :] - centers[None, :, :]).argmin(1)
    if (classes[:, 0] == classes[:, 1]).mean() < 0.95:
        return None
    return centers[centers[:, 0].argsort()]


class Bridge:
    response = staticmethod(chroma)

    @classmethod
    def learn(cls, train, val, seed, *, response=chroma):
        found = discover(train, seed, response)
        if found is None:
            return None
        self = cls()
        self.response = response
        self.cut, self.axis = found
        samples = []
        profiles = []
        for image in train:
            im = self.orient(image)
            boxes = ends(im, self.cut, self.response)
            if len(boxes) != 2:
                continue
            result = measure(im, boxes, self.cut, self.response)
            if result is None or result[1] is None:
                continue
            mask, points, color = result
            a, b = boxes
            relative = (points - [a[1], b[1]]) / [a[3], b[3]]
            samples.append(
                [
                    a[3],
                    b[3],
                    *color,
                    mask.sum() / mask.shape[1],
                    mask.shape[1],
                    *relative,
                ]
            )
            for j, (x, y, w, h) in enumerate(boxes):
                edge = x if j else x + w - 1
                indices = edge + (1 if j else -1) * np.arange(im.shape[1] // 4)
                if indices.min() >= 0 and indices.max() < im.shape[1]:
                    profiles.append(im[y : y + h, indices].mean((0, 2)))
        if len(samples) < len(train) * 0.9 or not profiles:
            return None
        rows = np.array(samples)
        labels = feature_modes(rows[:, :2], seed)
        if len(np.unique(labels)) < 2:
            return None
        self.heights = np.array(
            [np.median(rows[labels == i, :2]) for i in np.unique(labels)]
        )
        self.pairs = [
            correspondence(rows[labels == i, 7:], seed) for i in np.unique(labels)
        ]
        if any(c is None for c in self.pairs):
            return None
        self.pitch = float(
            np.median(
                [h / len(c) for h, c in zip(self.heights, self.pairs, strict=True)]
            )
        )
        self.gap = float(np.min(rows[:, 6]))
        self.width = float(np.median(rows[:, 5]))
        self.thick = float(np.max(rows[:, 5]))
        profile = np.mean(profiles, axis=0)
        smooth = cv.GaussianBlur(profile[:, None], (1, 9), 2)[:, 0]
        self.depth = int(np.argmax(-np.diff(smooth)) + 1)
        self.net = fit_colors(rows[:, 2:5], labels, seed)
        self.report = {
            "pairs": [p.tolist() for p in self.pairs],
            "heights": self.heights.tolist(),
            "pitch": self.pitch,
            "depth": self.depth,
            "width": self.width,
            "gap": self.gap,
            "thick": self.thick,
            "count": len(rows),
        }
        if self.depth < self.pitch or self.pitch < self.width:
            return None
        if any(self.options(im) for im in val):
            return None
        return self

    def orient(self, im):
        return im.swapaxes(0, 1).copy() if self.axis else im

    @torch.no_grad()
    def options(self, image, *, span_cut=None, support_model=None):
        im = self.orient(image)
        boxes = ends(im, self.cut, self.response)
        out = np.zeros(im.shape[:2], "uint8")
        kind = None
        if len(boxes) == 1:
            x, y, w, h = boxes[0]
            right = x + w / 2 < im.shape[1] / 2
            start, end = (x + w, im.shape[1]) if right else (0, x)
            if end - start < self.gap:
                return {}
            bw = cv.morphologyEx(
                np.uint8(self.response(im[:, start:end]) > self.cut / 2),
                cv.MORPH_OPEN,
                np.ones((3, 3), "uint8"),
            )
            _, ids, stats, _ = cv.connectedComponentsWithStats(bw)
            if len(stats) < 2:
                return {}
            i = stats[1:, 2].argmax() + 1
            if stats[i, 2] < self.gap * 0.75:
                return {}
            yy, xx = np.nonzero(ids == i)
            tip = xx.max() if right else xx.min()
            a, b = (xx < self.pitch), (xx > tip - self.pitch)
            if not right:
                a, b = (xx > xx.max() - self.pitch), (xx < tip + self.pitch)
            if not a.any() or not b.any():
                return {}
            cy = y + h / 2 + np.median(yy[b]) - np.median(yy[a])
            box_at(out, start + tip, cy, self.depth, h + self.width)
            kind = "end"
        elif len(boxes) == 2:
            a, b = boxes
            left = a[0] + a[2]
            right = b[0]
            if right - left < self.gap * 0.75:
                return {}
            mask, points, color = measure(
                im, boxes, self.cut if span_cut is None else span_cut, self.response
            )
            heights = np.array([a[3], b[3]])
            centers = np.array([a[1], b[1]]) + heights / 2
            sizes = np.abs(heights[:, None] - self.heights).argmin(1)
            if not mask.any():
                # Keep fragmented links separate from complete absence.
                raw = self.response(im[:, left:right]) > self.cut / 2
                if (
                    cv.morphologyEx(
                        np.uint8(raw), cv.MORPH_OPEN, np.ones((3, 3), "uint8")
                    ).sum()
                    > self.width * (right - left) * 0.25
                ):
                    return {}
                polygon(out, left, right, *centers, (heights.mean() + self.width) / 2)
                kind = "missing"
            elif points is not None:
                label = int(
                    self.net(
                        torch.tensor(color, dtype=torch.float32) / 127.5 - 1
                    ).argmax()
                )
                if mask.sum() / (right - left) > self.thick * 1.5:
                    out[:, left:right] = mask
                    kind = "multiple"
                elif (
                    support_model is not None
                    and (
                        learned := support_model.options(
                            self, out.shape, boxes, (mask, points, color)
                        )
                    )
                    is not None
                ):
                    out = learned
                    kind = "type"
                elif support_model is None and (sizes != label).any():
                    out[:, left:right] = mask
                    expected = self.heights[label]
                    for i, (edge, y, h) in enumerate(
                        zip((left, right), centers, heights, strict=True)
                    ):
                        delta = max(abs(h - expected), abs(heights[0] - heights[1]))
                        cx = edge + (1 if i else -1) * self.depth / 2
                        for sign in (-1, 1):
                            offset = h / 2 + (1 if h < expected else -1) * delta / 2
                            box_at(
                                out,
                                cx,
                                y + sign * offset,
                                self.depth,
                                delta + self.width / 2,
                            )
                    kind = "type"
                else:
                    pairs = self.pairs[label]
                    slots = np.abs((points - centers) / heights + 0.5 - pairs).argmin(0)
                    if slots[0] != slots[1]:
                        candidates = centers + (pairs[slots] - 0.5) * heights
                        reach = np.abs(candidates[1] - candidates[0]).mean()
                        polygon(
                            out,
                            left,
                            right,
                            *candidates.mean(0),
                            (reach + self.pitch + self.width) / 2,
                        )
                        kind = "position"
        return {} if kind is None else {kind: out.T > 0 if self.axis else out > 0}


class BridgeInspector:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, prior, train, val, seed):
        return cls(prior, Bridge.learn(train, val, seed))

    def predict(self, im):
        if self.model is not None:
            options = self.model.options(im)
            if options:
                return next(iter(options.values()))
        return self.prior.predict(im)
