"""Locate moving patches nested inside a variable appearance region."""

import cv2 as cv
import numpy as np

from .data import pose, translate
from .discovery import appearance_modes
from .mode_islands import fields, islands


def detail(im):
    x = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    return x - cv.blur(x, (13, 13))


def boxes(d, outer):
    smooth = cv.GaussianBlur(d, (0, 0), 2)
    holes = outer & (smooth <= smooth.max() * 0.3)
    stats = cv.connectedComponentsWithStats(np.uint8(holes))[2][1:]
    return [
        (int(x), int(y), int(w), int(h))
        for x, y, w, h, area in stats
        if area >= outer.sum() * 0.02 and area >= 0.5 * w * h
    ]


def locate(im, ref, box, global_search=False):
    x, y, w, h = box
    if global_search:
        a, b = 0, 0
        search = im
    else:
        a, b = max(0, x - w // 3), max(0, y - h // 2)
        search = im[b : y + h + h // 2, a : x + w + w // 3]
    _, score, _, (u, v) = cv.minMaxLoc(
        cv.matchTemplate(search, ref, cv.TM_CCOEFF_NORMED)
    )
    return np.array([a + u, b + v, score])


class Track:
    def __init__(self, views, val, box):
        x, y, w, h = box
        self.box = box
        ref = views[0][y : y + h, x : x + w]
        for _ in range(3):
            aligned = []
            for im in views:
                u, v, _ = locate(im, ref, box)
                a, b = int(u), int(v)
                aligned.append(im[b : b + h, a : a + w])
            ref = np.mean(aligned, axis=0)
        self.ref = ref
        rows = np.stack([locate(im, ref, box) for im in views + val])
        self.low = float(rows[:, 2].min())
        self.center = np.median(rows[:, :2], axis=0)
        self.extent = np.max(abs(rows[:, :2] - self.center), axis=0)
        self.dims = np.array([w, h])

        coeff = np.stack(
            [self.strength(im, row) for im, row in zip(views + val, rows, strict=True)]
        )
        self.floor = float(coeff.min())
        self.median = float(np.median(coeff))

    def strength(self, view, row):
        x, y = np.int32(row[:2])
        w, h = self.dims
        return float(
            (view[y : y + h, x : x + w] * self.ref).sum()
            / max(1.0, (self.ref**2).sum())
        )

    def report(self):
        return {
            "box": self.box,
            "center": self.center.tolist(),
            "extent": self.extent.tolist(),
            "low": self.low,
            "floor": self.floor,
            "median": self.median,
        }

    def find(self, view):
        return locate(view, self.ref, self.box, True)


class Tracks:
    def __init__(self, aligned, template, val, seed, *, controls=True):
        self.template = template
        d, _ = fields(aligned, appearance_modes(aligned, seed))
        proposal = islands(d)
        if proposal is None:
            self.box = None
            self.parts = []
            self.identities = []
            return
        self.box, self.outer = proposal
        views = [detail(im) for im in aligned]
        from .track_identity import Identity

        registered = [translate(im, pose(im, template)) for im in val]
        held = [detail(im) for im in registered]
        self.parts = [Track(views, held, box) for box in boxes(d, self.outer)]

        self.identities = [
            Identity(aligned, registered, p.box, self.outer, seed) if controls else None
            for p in self.parts
        ]

    def options(self, im):
        shift = pose(im, self.template)
        z = translate(im, shift)
        view = detail(z)
        masks = {}
        for part, identity in zip(self.parts, self.identities, strict=True):
            row = part.find(view)
            local = locate(view, part.ref, part.box)
            strength = part.strength(view, local)
            weak = strength < part.floor or local[2] < part.low
            clear = strength < 0.75 * part.floor or local[2] < 0.75 * part.low
            away = (abs(row[:2] - part.center) > part.extent + 1).any()
            found = row[2] >= part.low and part.strength(view, row) >= part.floor
            displaced = away and found and weak
            missing = weak and not displaced
            if not (missing or displaced):
                continue
            x, y, _w, _h = part.box
            origin = np.array([x, y]) - shift
            current = origin + (row[:2] - part.center)
            color, neural = (
                identity.scores(z) > identity.limit
                if identity is not None
                else (False, False)
            )
            for key in (
                "clear",
                "confirm",
                "tint",
                "color",
                "neural",
                "either",
                "agree",
                "both",
                "fixed",
                "expanded",
                "missing" if missing else "displaced",
            ):
                if identity is None and key != "clear":
                    continue
                if missing and not {
                    "clear": clear,
                    "confirm": clear or neural,
                    "tint": clear or color,
                    "color": color,
                    "neural": neural,
                    "either": color or neural,
                    "agree": color and neural,
                }.get(key, True):
                    continue
                mask = masks.setdefault(key, np.zeros(view.shape, bool))
                margin = np.zeros(2) if key == "fixed" else part.extent
                if key == "expanded":
                    margin = margin * 1.5
                rectangle(mask, origin - margin, origin + part.dims + margin)
                if displaced:
                    rectangle(mask, current, current + part.dims)
        return masks


def rectangle(mask, start, end):
    x, y = np.maximum(0, np.rint(start).astype(int))
    u, v = np.maximum(0, np.rint(end).astype(int))
    mask[y:v, x:u] = True


class TrackInspector:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, prior, island_model, train, val, seed):
        from .data import register

        if island_model is None:
            return cls(prior, None)
        aligned, template, _ = register(train)
        model = Tracks(aligned, template, val, seed, controls=False)
        if model.box != island_model.box:
            return cls(prior, None)
        return cls(prior, model)

    def predict(self, im):
        if self.model is not None:
            mask = self.model.options(im).get("clear")
            if mask is not None and mask.any():
                return mask
        return self.prior.predict(im)
