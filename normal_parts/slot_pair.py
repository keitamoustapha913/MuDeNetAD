"""Resolve excess foreground by fitting two independent copies of a learned shape."""

import cv2 as cv
import numpy as np
import torch

from .axis_completion import Pose, features, grid, traces
from .constellation import measurements
from .slot_insert import SlotInsert, grow
from .slot_surface import SlotSurface


def templates(atlas):
    r = atlas.r
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    ref = np.uint8(atlas.foreground(atlas.reference))
    bank = []
    for a in np.deg2rad(np.arange(0, 360, 5)):
        u = np.array([np.cos(a), np.sin(a)])
        idx = grid([2 * r, r], u * [1, -1], x, y)
        mask = cv.remap(ref, idx, None, cv.INTER_NEAREST) > 0
        bank.append((mask.astype("f"), u))
    return bank


def match(fg, bank):
    r = len(bank[0][0]) // 2
    padded = np.pad(np.float32(fg), r)
    best = -1
    for template, u in bank:
        score = cv.matchTemplate(padded, template, cv.TM_CCORR_NORMED)
        _, peak, _, pos = cv.minMaxLoc(score)
        if peak > best:
            best = peak
            matched = template, u, pos
    template, u, (x, y) = matched
    mask = np.zeros_like(padded)
    mask[y : y + 2 * r + 1, x : x + 2 * r + 1] = template
    return best, mask[r:-r, r:-r] > 0, (x, y), u


def calibrate(model, bank, val):
    atlas = model.model.atlas
    peaks = []
    for j, im in enumerate(val):
        region = model.labels == (j % atlas.count)
        x, y, w, h = cv.boundingRect(np.uint8(region))
        sl = np.s_[y : y + h, x : x + w]
        fg = (atlas.foreground(im) & region)[sl]
        peaks.append(match(fg, bank)[0])
    if not peaks:
        raise ValueError("Missing validation images")
    return float(min(peaks) - 3 * np.std(peaks))


@torch.no_grad()
def detect(model, bank, im):
    atlas = model.model.atlas
    mass = measurements(im, model.cut, model.labels, atlas.count)[0][:, 0] / model.mass
    if mass.min() < 0.75 or mass.max() <= 1.5:
        return [], {}
    present = atlas.foreground(im)
    masks = {
        key: np.zeros_like(present)
        for key in (
            "two",
            "project",
            "single",
            "remaining",
            "core",
            "neural",
            "visible",
        )
    }
    scores = []
    for index in np.flatnonzero(mass > 1.5):
        region = model.labels == index
        x, y, w, h = cv.boundingRect(np.uint8(region))
        sl = np.s_[y : y + h, x : x + w]
        fg = (present & region)[sl]
        first, one, p, u = match(fg, bank)
        remain = fg & ~grow(one)
        second, two, q, v = match(remain, bank)
        scores.append([first, second])
        projected = grow(one | two)
        neural = projected.copy()
        visible = projected.copy()
        for center, direction in ((p, u), (q, v)):
            a, b = [
                tuple(np.int32(np.rint(center + direction * t)))
                for t in (atlas.start, atlas.end)
            ]
            line = np.zeros(fg.shape, "B")
            cv.line(line, a, b, 1, 3)
            projected |= line > 0
            pose = Pose(np.array(center) + [x, y], direction, atlas.size, 0)
            view = pose.crop(im, atlas.r)
            offset = model.model.net(
                torch.from_numpy(features(atlas, view, pose, im.shape))
            ).item()
            _, observed, _ = traces(atlas, view)
            for target, dy in [(neural, offset), (visible, observed)]:
                line.fill(0)
                end = tuple(
                    np.int32(
                        np.rint(
                            center
                            + direction * atlas.end
                            + direction[::-1] * [-1, 1] * dy
                        )
                    )
                )
                cv.line(line, a, end, 1, 3)
                target |= line > 0
        masks["neural"][sl] |= neural
        masks["visible"][sl] |= visible
        masks["two"][sl] |= grow(fg)
        masks["project"][sl] |= projected
        n, l, stats, _ = cv.connectedComponentsWithStats(np.uint8(remain))
        if n > 1:
            part = l == (stats[1:, 4].argmax() + 1)
            masks["single"][sl] |= grow(part)
            masks["core"][sl] |= part
        masks["remaining"][sl] |= grow(remain)
    return scores, masks


def limits_from(cal):
    if not cal:
        raise ValueError("Missing validation images")
    return {k: max(sizes[k] for _, _, sizes in cal) for k in cal[0][2]}


def choose(scores, sizes, floor, low, mass, areas, limits, prior, mode="full"):
    if mode == "before":
        return None
    if (
        mode in ("full", "insert", "unfiltered", "bright", "base")
        and low >= 0.75 * mass
    ):
        feature = {"bright": "bright", "unfiltered": "none"}.get(mode, "diff")
        keys = [level + feature + "wide" for level in ("soft", "base", "firm")]
        if mode == "base":
            keys = [keys[1]]
        if (
            any(areas[key] > limits[key] for key in keys)
            and areas[keys[0]] > 0.6 * prior
        ):
            return keys[0]
    if not scores or mode in ("insert", "unfiltered", "bright", "base"):
        return None
    if mode == "bodies" or sizes["two"] > 1.15 * sizes["project"]:
        return "two"
    if min(row[1] for row in scores) < floor:
        return "remaining" if sizes["remaining"] else None
    return mode if mode in ("project", "neural") else "visible"


class SlotInspector:
    @classmethod
    def learn(cls, train, val, seed):
        surface = SlotSurface.learn(train, val, seed)
        if surface is None:
            return None
        insert = SlotInsert.fit(train, seed)
        if insert is None:
            return None
        return cls(surface, insert, val)

    def __init__(self, surface, insert, val):
        self.surface = surface
        self.insert = insert
        self.bank = templates(surface.model.atlas)
        self.floor = calibrate(surface, self.bank, val)
        cal = []
        for im in val:
            low, high, opts = insert.responses(im)
            cal.append([low, high, {k: int(v.sum()) for k, v in opts.items()}])
        self.limits = limits_from(cal)

    def predict(self, im, prior):
        low, _, opts = self.insert.responses(im)
        scores, pairs = detect(self.surface, self.bank, im)
        key = choose(
            scores,
            {k: int(v.sum()) for k, v in pairs.items()},
            self.floor,
            low,
            self.surface.mass,
            {k: int(v.sum()) for k, v in opts.items()},
            self.limits,
            int(prior.sum()),
        )
        if key == "softdiffwide":
            return self.insertion(im, opts)

        return opts.get(key, pairs.get(key, prior))

    def insertion(self, im, opts):
        return opts["softdiffwide"]
