"""Learn relative motion between a recurring detail and the print around it."""

from collections.abc import Callable
from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_surface_presence as previous
from .shared_imprint import Imprint, Print, crop
from .shared_placements import Placements
from .shared_variants import Variants, register


def split(templates):
    spread = np.std(np.asarray(templates, dtype="f"), axis=0).max(2)
    _, binary = cv.threshold(spread.astype("B"), 0, 1, cv.THRESH_OTSU)
    n, labels, stats, _ = cv.connectedComponentsWithStats(binary)
    border = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    ids = [i for i in range(1, n) if i not in border]
    if not ids:
        return None
    which = max(ids, key=lambda i: stats[i, 4])
    x, y, w, h, area = stats[which]
    if area < 0.01 * spread.size:
        return None
    inside = np.zeros_like(binary)
    inside[y : y + h, x : x + w] = 1
    outer = 1 - cv.dilate(inside, np.ones((13, 13), "B"))
    return (inside, outer) if outer.any() else None


def contrast(im):
    x = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    return x - cv.GaussianBlur(x, (0, 0), 3)


def measure(image, template, masks):
    a = contrast(image)
    b = contrast(template)
    points = []
    for mask in masks:
        left, top, w, h = cv.boundingRect(mask)
        r = np.s_[top : top + h, left : left + w]
        scores = cv.matchTemplate(a, b[r], cv.TM_CCORR_NORMED, mask=mask[r].copy())
        _, v, _, (x, y) = cv.minMaxLoc(np.where(np.isfinite(scores), scores, 0))
        points.append((x - left, y - top, v))
    return np.array(points)


def footprint(template, inside):
    edge = np.abs(contrast(template))
    pixels = np.argwhere((edge > edge[inside > 0].std()) & (inside > 0))
    if len(pixels) < 3:
        return None
    return cv.fillConvexPoly(
        np.zeros_like(inside), cv.convexHull(pixels[:, ::-1].astype("i")), 1
    )


def features(pairs):
    return torch.cat([(pairs[:, 0, :2] - pairs[:, 1, :2]).abs(), pairs[:, :, 2]], 1)


@torch.random.fork_rng(devices=[])
def train(rows, seed):
    torch.manual_seed(seed)
    x = torch.tensor(rows, dtype=torch.float32)
    pairs = torch.stack(
        [x[:, 0].repeat_interleave(len(x), 0), x[:, 1].repeat(len(x), 1)], 1
    )
    z = features(pairs)
    mean = z.mean(0)
    std = z.std(0).clamp_min(0.01)
    net = nn.Sequential(nn.Linear(4, 24), nn.SiLU(), nn.Linear(24, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(400):
        shuffled = z[torch.randint(len(z), (len(x),))]
        u = torch.cat([features(x), shuffled])
        p = net((u - mean) / std).flatten()
        loss = (
            nn.functional.softplus(p[: len(x)]).mean()
            + nn.functional.softplus(-p[len(x) :]).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def predict(points):
        u = features(torch.tensor(points, dtype=torch.float32))
        return net((u - mean) / std).flatten().numpy()

    return predict


def whole(image, origin, template):
    h, w = template.shape[:2]
    margin = max(h, w)
    x, y = origin + 32
    matrix = np.float32([[1, 0, x - margin], [0, 1, y - margin]])
    view = cv.warpAffine(
        image,
        matrix,
        (w + 2 * margin, h + 2 * margin),
        flags=cv.INTER_NEAREST | cv.WARP_INVERSE_MAP,
        borderMode=cv.BORDER_REFLECT,
    )
    _, v, _, (a, b) = cv.minMaxLoc(
        cv.matchTemplate(contrast(view), contrast(template), cv.TM_CCORR_NORMED)
    )
    return np.array([a - margin + 32, b - margin + 32, v])


def locate(model, ref, masks, image):
    x, shift = register(image)
    g = model.scores(x)[0]
    patch, origin = crop(image, shift, ref.box)
    template = ref.templates[g]
    return g, origin, measure(patch, template, masks), whole(image, origin, template)


def place(shape, mask, points):
    output = np.zeros(shape, bool)
    for x, y in np.rint(points).astype(int):
        output |= (
            cv.warpAffine(
                mask,
                np.float32([[1, 0, x], [0, 1, y]]),
                shape[::-1],
                flags=cv.INTER_NEAREST,
            )
            > 0
        )
    return output


def jitter(pairs):
    """Allow one cell of localization uncertainty along each axis."""
    batches = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            shifted = pairs.copy()
            shifted[:, 0, :2] += [dx, dy]
            batches.append(shifted)
    return np.concatenate(batches)


@dataclass
class Nested:
    model: Variants
    ref: Print
    masks: tuple
    shapes: list
    score: Callable
    limit: float
    raw: float
    distance: float
    weighted: float
    confidence: np.ndarray
    low: np.ndarray
    high: np.ndarray
    typical: np.ndarray

    @classmethod
    def learn(cls, images, valid, seed):
        model = Variants.learn(images, valid, seed)
        parts = Placements.learn(model, images, valid, seed)
        imprint = Imprint.learn(parts, images, valid)
        if imprint is None:
            return None
        refs = [r for r in imprint.refs if len(r.templates) > 1]
        if len(refs) != 1:
            return None
        ref = refs[0]
        masks = split(ref.templates)
        if masks is None:
            return None
        shapes = [footprint(t, masks[0]) for t in ref.templates]
        if any(s is None for s in shapes):
            return None
        rows = [locate(model, ref, masks, im) for im in [*images, *valid]]
        pairs = np.stack([r[2] for r in rows])
        labels = np.stack([r[3] for r in rows])
        score = train(pairs[: len(images)], seed)
        distance = np.linalg.norm(pairs[:, 0, :2] - pairs[:, 1, :2], axis=1)
        return cls(
            model,
            ref,
            masks,
            shapes,
            score,
            score(jitter(pairs)).max(),
            score(pairs).max(),
            distance.max(),
            (distance * pairs[:, :, 2].prod(1)).max(),
            pairs[:, :, 2].min(0),
            labels.min(0),
            labels.max(0),
            np.median(labels[:, :2], 0),
        )

    def options(self, image, prior):
        outputs = dict.fromkeys(
            (
                "prior",
                "distance",
                "weighted",
                "raw",
                "expected",
                "paired",
                "whole",
                "joint",
            ),
            prior,
        )
        if prior.any():
            return outputs
        g, origin, pair, label = locate(self.model, self.ref, self.masks, image)
        points = pair[:, :2] + origin
        detail = self.shapes[g]
        score = self.score(pair[None])[0]
        both = place(prior.shape, detail, points)
        distance = np.linalg.norm(points[0] - points[1])
        if distance * pair[:, 2].prod() > self.weighted:
            outputs["weighted"] = both
        if distance > self.distance:
            outputs["distance"] = both
        if score > self.raw:
            outputs["raw"] = both
        if (
            label[2] >= self.low[2]
            and ((label[:2] < self.low[:2]) | (label[:2] > self.high[:2])).any()
        ):
            outputs["whole"] = outputs["joint"] = place(
                prior.shape,
                np.ones_like(detail),
                origin + np.stack([label[:2], self.typical]),
            )
        if score > self.limit and (pair[:, 2] >= self.confidence).all():
            outputs["expected"] = place(prior.shape, detail, points[1:])
            outputs["paired"] = outputs["joint"] = both
        return outputs


@dataclass
class Inspector:
    base: previous.Inspector
    nested: Nested | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            previous.Inspector.learn(sources, images, valid, seed),
            Nested.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return self.nested.options(image, prior)["joint"] if self.nested else prior
