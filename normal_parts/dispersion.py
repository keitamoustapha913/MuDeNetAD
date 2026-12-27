"""Measure whether a learned material boundary has shifted or disappeared."""

import cv2 as cv
import numpy as np

from .materials import saturation
from .repeatable import interior


def split_score(p, m, axis):
    # Minimize disagreement with a single boundary between the two materials.
    a = (p * m).sum(1 - axis)
    b = ((1 - p) * m).sum(1 - axis)
    cost = np.r_[0, np.cumsum(b - a)] + a.sum()
    return int(cost.argmin()), float(cost.min() / m.sum())


class Split:
    def __init__(self, model, ids):
        self.ids = ids
        left, right = [model.masks[i] for i in ids]
        self.mask = left | right
        delta = np.argwhere(right).mean(0) - np.argwhere(left).mean(0)
        self.axis = int(np.abs(delta).argmax())
        if delta[self.axis] < 0:
            self.ids = ids[::-1]
        self.core = interior(self.mask)
        self.grid = np.indices(left.shape)[self.axis]
        self.mid = split_score(
            model.masks[self.ids[0]].astype("f"), self.core, self.axis
        )[0]

    def measure(self, p, fg):
        i, j = self.ids
        prob = p[:, :, i] / (p[:, :, i] + p[:, :, j] + 1e-6)
        loc, error = split_score(prob, self.core, self.axis)
        return np.array([loc, error, fg[self.core].mean(), prob[self.core].mean()])

    def options(self, p, fg):
        loc, error, fill, frac = self.measure(p, fg)
        low, high = self.limits
        out = {}
        # Require a full compartment and a departure larger than ordinary shifts.
        if fill < 0.9 * low[2]:
            return out
        span = np.ptp(self.grid[self.core])
        if error > max(0.1, high[1] * 1.5) and 0.1 < frac < high[3] + 0.05:
            out["mixed"] = self.mask
        if loc < low[0] - 0.1 * span or loc > high[0] + 0.1 * span:
            a, b = sorted([self.mid, loc])
            delta = self.mask & (self.grid >= a) & (self.grid < b)
            if delta.any():
                out["shift"] = delta
                if (
                    loc >= self.grid[self.core].max()
                    or loc <= self.grid[self.core].min()
                ):
                    delta = self.mask & (
                        self.grid >= self.mid
                        if loc > self.mid
                        else self.grid < self.mid
                    )
                out["extend"] = delta
        for i in self.ids:
            native = self.mask & (p.argmax(2) == i)
            if native.any():
                out[f"native_{i}"] = native
        return out


class Dispersion:
    def __init__(self, model, level, val):
        self.model = model
        self.level = level
        self.regions = []
        for i in set(model.parents):
            ids = [j for j, k in enumerate(model.parents) if k == i]
            if len(ids) == 2:
                self.regions.append(Split(model, ids))
        pairs = [self.encode(im) for im in val]
        for region in self.regions:
            x = np.stack([region.measure(*pair) for pair in pairs])
            region.limits = np.array([x.min(0), x.max(0)])

    def encode(self, im):
        p = self.model.prob(im)
        fg = cv.resize(saturation(im), p.shape[1::-1]) > self.level
        return p, fg

    def options(self, im):
        p, fg = self.encode(im)
        out = {}
        stats = []
        for region in self.regions:
            stats.append(region.measure(p, fg).tolist())
            for key, mask in region.options(p, fg).items():
                out.setdefault(key, np.zeros_like(mask))
                out[key] |= mask
        return stats, {
            k: cv.resize(np.uint8(m), im.shape[1::-1], interpolation=cv.INTER_NEAREST)
            > 0
            for k, m in out.items()
        }


def spill(fg, support):
    outside = fg & ~support
    size, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(outside))
    if size == 1:
        return outside
    return labels == 1 + stats[1:, 4].argmax()


class Refinement:
    def __init__(self, model, train, val, seed):
        from .materials import coverage_level
        from .region_noise import Noise

        self.level, _ = coverage_level(train)
        self.split = Dispersion(model, self.level, val)
        self.noise = Noise(model, train, val, seed)
        self.model = model
        self.support = np.zeros(train.shape[1:3], bool)
        for im in train:
            self.support |= saturation(im) > self.level
        self.limit = max(
            spill(saturation(im) > self.level, self.support).sum() for im in val
        )
        self.areas = [
            int(
                cv.resize(
                    np.uint8(m), train.shape[1:3][::-1], interpolation=cv.INTER_NEAREST
                ).sum()
            )
            for m in model.masks
        ]

    def options(self, im):
        _stats, opts = self.split.options(im)
        peaks, patches = self.noise.options(im)
        opts.update(patches)
        outside = spill(saturation(im) > self.level, self.support)
        if outside.sum() > self.limit * 1.5:
            opts["spill"] = cv.dilate(np.uint8(outside), np.ones((9, 9), "uint8")) > 0
        return peaks, opts

    def report(self):
        return {
            "areas": self.areas,
            "parents": self.model.parents,
            "limits": self.noise.limits.tolist(),
            "ordinary": np.diag(self.model.typical).tolist(),
            "spill": int(self.limit),
        }


def choose(report, area, peaks, options, mode):
    if mode == "before":
        return None
    areas = report["areas"]
    if mode == "balanced":
        if "spill" in options and (area == 0 or area > sum(areas)):
            return "spill"
        if not area:
            for j, peak in enumerate(peaks):
                if report["parents"].count(j) > 1 and peak > report["limits"][j]:
                    return f"local_{j}_0.0"
            return None
        if areas.count(area) == 1:
            i = areas.index(area)
            j = report["parents"][i]
            key = f"local_{j}_0.0"
            if key in options:
                size = options[key][1]
                if (
                    "mixed" in options
                    and size < area * 0.15
                    and report["ordinary"][i] > 0.8
                ):
                    return key
                if (
                    f"native_{i}" in options
                    and "mixed" not in options
                    and "extend" not in options
                    and size > area * 0.1
                ):
                    return key
        mode = "native"
    if mode in ("full", "extra", "strong") and "spill" in options:
        return "spill"
    if area == 0:
        if mode in ("extra", "strong"):
            for i, peak in enumerate(peaks):
                if peak > report["limits"][i] * (1.2 if mode == "strong" else 1):
                    return f"local_{i}_0.0"
        return None
    if mode != "local":
        for name in ("mixed", "extend"):
            if name in options:
                return name
    if areas.count(area) != 1:
        return None
    i = areas.index(area)
    j = report["parents"][i]
    if mode != "split" and report["parents"].count(j) == 1 and peaks[j] > 1.3:
        return f"local_{j}_0.0"
    if mode in ("full", "extra", "strong", "native"):
        key = f"native_{i}"
        if key in options:
            if report["ordinary"][i] > 0.8 and peaks[j] > 2.5:
                return f"local_{j}_0.0"
            if options[key][1] > area * 0.5:
                return key
    return None


class DispersionInspector:
    def __init__(self, prior, detector):
        self.prior = prior
        self.detector = detector

    @classmethod
    def learn(cls, prior, model, train, val, seed):
        return cls(
            prior, Refinement(model, train, val, seed) if model is not None else None
        )

    def predict(self, im):
        previous = self.prior.predict(im)
        if self.detector is None:
            return previous
        peaks, masks = self.detector.options(im)
        sizes = {name: (None, int(mask.sum())) for name, mask in masks.items()}
        key = choose(
            self.detector.report(), int(previous.sum()), peaks, sizes, "balanced"
        )
        return masks.get(key, previous)
