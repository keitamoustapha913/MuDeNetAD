"""Learn a pair of recurring lengths and localize ambiguous replacements."""

from collections import Counter
from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_enclosure as room
from . import shared_extras as extras
from . import shared_roaming as roaming
from . import shared_subtypes as sub


def residual(im, c, model, background, area):
    size = len(model.types.moving.template)
    f, _ = sub.profiles(im, c, size)
    lab = sub.probs(model.types.classifier, f).argmax(-1)
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    xy, shape = extras.native(im, c, size)
    scale = max(1, round(max(shape) / size))
    known = np.stack(
        [
            extras.place(g, pt, *model.references[j], scale)
            for pt, j in zip(xy, lab, strict=True)
        ]
    ).any(0)
    roi = cv.resize(area, g.shape[::-1], interpolation=cv.INTER_NEAREST) > 0
    kernel = np.ones((2 * scale - 1,) * 2, "B")
    usable = roi & (cv.dilate(known.astype("B"), kernel) == 0)
    d = cv.subtract(g, background)
    if not usable.any():
        return np.zeros_like(g)
    threshold = cv.threshold(d[usable], 0, 255, cv.THRESH_OTSU)[0]
    return cv.morphologyEx(
        (usable & (d > threshold)).astype("B"), cv.MORPH_CLOSE, kernel
    )


def proposals(out):
    rows = []
    for cont in cv.findContours(out, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]:
        pt, (x, y), theta = cv.minAreaRect(cont)
        length = max(x, y)
        if (
            min(x, y) < 1
            or length < 2 * min(x, y)
            or cv.contourArea(cont) < x * y * 0.3
        ):
            continue
        angle = np.deg2rad(theta + 90 * (x < y))
        axis = np.array([np.cos(angle), np.sin(angle)])
        mid = np.array(pt)
        along = (cont[:, 0] - mid) @ axis
        cross = (cont[:, 0] - mid) @ np.array([-axis[1], axis[0]])
        # Orient from the wider end so different lengths share a common origin.
        if np.ptp(cross[along < -0.2 * length]) < np.ptp(cross[along > 0.2 * length]):
            axis = -axis
        rows.append((length, min(x, y), mid - axis * length / 2, axis))
    return rows


def modes(rows):
    if not any(rows):
        return []
    grid = np.arange(1, int(max(r[0] for rs in rows for r in rs)) + 1)
    votes = np.zeros_like(grid)
    for rs in rows:
        if rs:
            lengths = np.array([r[0] for r in rs])
            votes += (np.abs(lengths[:, None] - grid) < grid * 0.04).any(0)
    best = []
    while len(grid) and votes.max() > len(rows) * 0.5:
        k = grid[votes.argmax()]
        best.append(int(k))
        votes[abs(grid - k) < 0.15 * k] = 0
    return sorted(best)


def members(rows, sizes):
    return [
        (j, r) for r in rows for j, sz in enumerate(sizes) if abs(r[0] - sz) < 0.04 * sz
    ]


def align(gray, row, length, width):
    _, _, origin, axis = row
    grid = np.stack(
        np.meshgrid(np.arange(-width, length + width), np.arange(-width, width + 1)), 2
    )
    coord = grid @ np.stack([axis, [-axis[1], axis[0]]]) + origin
    return cv.remap(gray, coord.astype("f"), None, cv.INTER_LINEAR)


def verify(crop, ref, length, width):
    pad = width // 2
    template = ref[pad:-pad, width - pad : width + length + pad]
    m = cv.matchTemplate(crop[:, : length + 2 * width], template, cv.TM_CCOEFF_NORMED)
    _, v, _, (x, y) = cv.minMaxLoc(m)
    return v, x + pad - width, y - pad


def features(crops):
    return (
        torch.tensor(
            np.stack(
                [cv.resize(c, (48, 16), interpolation=cv.INTER_AREA) for c in crops]
            ),
            dtype=torch.float32,
        )
        / 128
        - 1
    )


@torch.random.fork_rng(devices=[])
def train(crops, labels, seed):
    torch.manual_seed(seed)
    x = features(crops)
    target = torch.tensor(labels)
    net = nn.Sequential(
        nn.Flatten(), nn.Linear(48 * 16, 24), nn.SiLU(), nn.Linear(24, 2)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for i in range(120):
        out = net(x if i % 2 else x.flip(1))
        loss = nn.functional.cross_entropy(out, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def paint(shape, rows, lengths, width, offsets, whole=False):
    mask = np.zeros(shape, "B")
    for (_, _, origin, axis), (_, dx, dy) in zip(rows, offsets, strict=True):
        normal = np.array([-axis[1], axis[0]])
        start = 0 if whole else min(lengths)
        points = [
            origin + axis * (x + dx) + normal * (y + dy)
            for x, y in [
                (start, -width),
                (max(lengths), -width),
                (max(lengths), width),
                (start, width),
            ]
        ]
        cv.fillConvexPoly(mask, np.rint(points).astype("int32"), 1)
    return mask > 0


@dataclass
class Lengths:
    model: extras.Extras
    background: np.ndarray
    area: np.ndarray
    sizes: list
    lengths: list
    width: int
    refs: list
    net: nn.Module
    floor: float
    complete: int

    @classmethod
    def learn(cls, model, area, images, valid, seed):
        if model is None or area is None or not len(valid):
            return None
        moving = model.types.moving
        bank = [*images, *valid]
        gray = [cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in bank]
        bg = np.median(gray[: len(images)], axis=0).astype("B")
        _, cs = roaming.dense(
            moving.net, list(map(roaming.thumb, bank)), moving.template
        )
        rows = [
            proposals(residual(im, c[: moving.count], model, bg, area))
            for im, c in zip(bank, cs, strict=True)
        ]
        sizes = modes(rows[: len(images)])
        if len(sizes) != 2:
            return None
        parts = [members(rs, sizes) for rs in rows]
        patterns = [tuple(sorted(j for j, r in rs)) for rs in parts]
        for patterns0 in (patterns[: len(images)], patterns[len(images) :]):
            if Counter(patterns0)[(0, 1)] <= len(patterns0) / 2:
                return None
        good = [
            (i, x) for i, x in enumerate(parts[: len(images)]) if patterns[i] == (0, 1)
        ]
        lengths = [
            round(np.median([r[0] for _, x in good for j, r in x if j == k]))
            for k in range(2)
        ]
        width = round(np.median([r[1] for _, x in good for j, r in x]))
        if width < 2:
            return None
        crops = [align(gray[i], r, max(lengths), width) for i, x in good for j, r in x]
        labels = [j for _, x in good for j, r in x]
        refs = [
            np.median(
                [a for a, j in zip(crops, labels, strict=True) if j == k], 0
            ).astype("B")
            for k in range(2)
        ]
        result = cls(
            model,
            bg,
            area,
            sizes,
            lengths,
            width,
            refs,
            train(crops, labels, seed),
            0.0,
            len(good),
        )
        # Abstain if an equal-length pair looks no stronger than a healthy false match.
        for i, rs in enumerate(parts):
            if patterns[i] in ((0, 0), (1, 1)):
                _, scores = result.matches(gray[i], rs)
                result.floor = max(result.floor, min(s[0] for s in scores))
        return result

    @torch.no_grad()
    def matches(self, gray, rs):
        crops = [align(gray, r, max(self.lengths), self.width) for _, r in rs]
        scores = [
            verify(a, self.refs[j], self.lengths[j], self.width)
            for a, (j, _) in zip(crops, rs, strict=True)
        ]
        return self.net(features(crops)).argmax(1).numpy(), scores

    def options(self, image):
        empty = np.zeros(image.shape[:2], bool)
        moving = self.model.types.moving
        _, cs = roaming.dense(moving.net, [roaming.thumb(image)], moving.template)
        rows = proposals(
            residual(
                image, cs[0, : moving.count], self.model, self.background, self.area
            )
        )
        rs = members(rows, self.sizes)
        if len(rs) != 2 or rs[0][0] != rs[1][0]:
            return (empty,) * 4
        labels, scores = self.matches(cv.cvtColor(image, cv.COLOR_BGR2GRAY), rs)
        if min(v[0] for v in scores) <= self.floor:
            return (empty,) * 4
        args = (empty.shape, [r for j, r in rs], self.lengths, self.width / 3, scores)
        mask = paint(*args)
        if not (labels == rs[0][0]).all():
            return mask, empty, empty, empty
        return mask, paint(*args, whole=True), paint(*args[:-1], [(0, 0, 0)] * 2), mask

    def predict(self, image):
        # Neural confirmation rejected a valid pair in each evaluation run.
        return self.options(image)[0]


@dataclass
class Inspector:
    base: extras.Inspector
    lengths: Lengths | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = extras.Inspector.learn(sources, images, valid, seed)
        area = room.discover(base.base.base.moving, images, valid)
        return cls(
            room.adapt(base, area),
            Lengths.learn(base.extras, area, images, valid, seed),
        )

    def predict(self, image):
        mask = self.base.predict(image)
        return mask if self.lengths is None else mask | self.lengths.predict(image)
