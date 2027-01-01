"""Segment added material inside automatically discovered repeated regions."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from . import shared_fragments as previous
from .shared_insert import Segment, complete, inputs, insert


def regions(layout, shape):
    h, w = shape
    labels = cv.resize(
        layout.labels.astype("i"), (w, h), interpolation=cv.INTER_NEAREST
    )
    inside = (
        cv.resize(layout.inside.astype("B"), (w, h), interpolation=cv.INTER_NEAREST) > 0
    )
    boxes = []
    for j in range(layout.count):
        _, cc, stats, _ = cv.connectedComponentsWithStats(
            ((labels == j) & inside).astype("B")
        )
        if len(stats) < 2:
            return []
        mask = cc == (stats[1:, 4].argmax() + 1)
        if not mask.any():
            return []
        rows, cols = [
            np.flatnonzero(c > 0.7 * c.max()) for c in (mask.sum(1), mask.sum(0))
        ]
        x, y = cols[0], rows[0]
        a, b = cols[-1] - x + 1, rows[-1] - y + 1
        gap = max(1, round(min(a, b) * 0.025))
        if min(a, b) < 2 * gap + 8:
            return []
        boxes.append(np.s_[y + gap : y + b - gap, x + gap : x + a - gap])
    return boxes


def tiles(im, boxes):
    return np.stack(
        [cv.resize(im[r], (64, 64), interpolation=cv.INTER_AREA) for r in boxes]
    )


@torch.random.fork_rng(devices=[])
def fit(data, seed):
    torch.manual_seed(seed)
    bg = np.median(data, axis=0).astype("f")
    bank = inputs(data, bg)
    pixels = bank[::5].permute(0, 2, 3, 1).reshape(-1, 3)
    mass = pixels.norm(dim=1)
    colors = pixels[mass >= mass.quantile(0.94)]
    net = Segment()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(1200):
        batch = bank[torch.randint(len(bank), (16,))]
        dirty, mask = insert(batch, colors, False)
        loss = F.binary_cross_entropy_with_logits(
            net(dirty), mask, pos_weight=torch.tensor(3.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), bg


@dataclass
class Additions:
    boxes: list
    net: torch.nn.Module
    bg: np.ndarray
    limit: float
    parts: previous.Fragments
    area_limit: float = 0
    raw_limit: float = 0

    @classmethod
    def learn(cls, layout, parts, images, valid, seed):
        if parts is None or layout is None:
            return None
        boxes = regions(layout, images[0].shape[:2])
        if not boxes:
            return None
        net, bg = fit(np.concatenate([tiles(im, boxes) for im in images[::3]]), seed)
        model = cls(boxes, net, bg, 0, parts)
        model.limit = max(model.rank(im)[0] for im in valid)
        model.raw_limit = max(residual(model, im)[0] for im in valid)
        model.area_limit = max(
            refine(model, im, residual(model, im))[0] for im in valid
        )
        return model

    @torch.no_grad()
    def rank(self, im):
        p = self.net(inputs(tiles(im, self.boxes), self.bg)).sigmoid()[:, 0].numpy()
        scores = p.sum((1, 2))
        j = scores.argmax()
        r = self.boxes[j]
        return scores[j], r, cv.resize(p[j], im[r].shape[1::-1])

    def options(self, im, prior):
        result = dict.fromkeys(("prior", "network", "shape", "complete"), prior)
        peak, r, field = self.rank(im)
        if peak > self.limit:
            support = field > 0.25
            remaining = (
                (previous.contrast(im[r]) > self.parts.threshold) & ~support
            ).sum()
            if (
                remaining > 0.7 * self.parts.typical
                and prior.sum() <= 2 * support.sum()
                and support.any()
            ):
                candidate = support
                masks = complete(im[r], field)
                if (
                    "join18" in masks
                    and masks["join18"][1].sum() <= 1.5 * support.sum()
                ):
                    candidate = masks["join18"][1]
                mask = np.zeros_like(prior)
                mask[r] = candidate
                result["network"] = result["complete"] = mask
        result["unguarded"] = result["network"]
        if prior.any():
            raw = residual(self, im)
            area, r, hull, ratio = raw
            if (
                area > self.raw_limit
                and ratio > 0.8
                and hull.sum() <= prior.sum() <= 3 * hull.sum()
            ):
                mask = np.zeros_like(prior)
                mask[r] = hull
                result["unguarded"] = mask
            area, r, hull, ratio = refine(self, im, raw)
            if (
                area > self.area_limit
                and ratio > 0.8
                and hull.sum() <= prior.sum() <= 3 * hull.sum()
            ):
                mask = np.zeros_like(prior)
                mask[r] = hull
                result["shape"] = result["complete"] = mask
        return result


def elongated(hull):
    a, b = cv.minAreaRect(np.argwhere(hull).astype("f"))[1]
    return max(a, b) >= 2 * max(1, min(a, b))


def refine(obj, im, raw):
    area, r, hull, ratio = raw
    if not area or not elongated(hull):
        ratio = 0.0
    # An intact shape can match the inserted material more strongly than
    # a partially occluded neighbor. Also check isolated pieces directly.
    z = previous.contrast(im[r])
    _, cc, stats, _ = cv.connectedComponentsWithStats(
        (z > obj.parts.threshold).astype("B")
    )
    for j in np.flatnonzero(stats[1:, 4] > 0.5 * obj.parts.typical) + 1:
        if stats[1:, 4].sum() - stats[j, 4] < 0.7 * obj.parts.typical:
            continue
        points = np.argwhere(cc == j)[:, ::-1].copy().astype("i")
        h = cv.fillConvexPoly(np.zeros_like(z), cv.convexHull(points), 1) > 0
        q = len(points) / h.sum()
        if q > ratio and elongated(h):
            area, hull, ratio = stats[j, 4], h, q
    return area, r, hull, ratio


def residual(obj, im):
    z = previous.contrast(im)
    r = max(obj.boxes, key=lambda r: (z[r] > obj.parts.threshold).sum())
    v = z[r]
    size = tuple(np.array(v.shape[::-1]) // 2)
    f = cv.resize(v, size, interpolation=cv.INTER_AREA).astype("f")
    a = obj.parts.body
    s = len(a)
    v2 = cv.copyMakeBorder(f, s // 2, s // 2, s // 2, s // 2, cv.BORDER_CONSTANT)
    scores = []
    for d in range(0, 180, 5):
        m = cv.getRotationMatrix2D((s // 2, s // 2), d, 1)
        t = cv.warpAffine(a, m, (s, s))
        k = cv.matchTemplate(v2, t, cv.TM_CCORR)
        _, val, _, p = cv.minMaxLoc(k)
        scores.append((val, p, t))
    _, (x, y), t = max(scores, key=lambda a: a[0])
    target = np.zeros_like(v2)
    target[y : y + s, x : x + s] = t
    target = cv.resize(
        target[s // 2 : s // 2 + size[1], s // 2 : s // 2 + size[0]], v.shape[::-1]
    )
    left = (v > obj.parts.threshold) & (target < 30)
    n, l, st, _ = cv.connectedComponentsWithStats(left.astype("B"))
    if n <= 1:
        return 0, r, left, 0
    j = 1 + st[1:, 4].argmax()
    points = np.argwhere(l == j)[:, ::-1].copy().astype("i")
    hull = cv.fillConvexPoly(np.zeros_like(v), cv.convexHull(points), 1) > 0
    return st[j, 4], r, hull, st[j, 4] / hull.sum()


@dataclass
class Inspector:
    base: previous.Inspector
    additions: Additions | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        return cls(
            base,
            Additions.learn(
                previous.find_layout(base), base.fragments, images, valid, seed
            ),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.additions is None
            else self.additions.options(image, prior)["complete"]
        )
