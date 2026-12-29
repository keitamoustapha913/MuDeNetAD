"""Separate evidence for a surface warning from its learned spatial extent."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .site_bruise import crops, distress
from .site_crowd import locate
from .site_glyph import learn as train_zone
from .site_glyph import response as zone_response
from .site_manifold import Crowd, choose, project
from .site_surround import (
    Surround,
    limits,
    neighborhoods,
    patches,
    proposal,
    scores,
    strongest,
)
from .site_trust import Gate


def simulate(cubes, models, seed):
    rng = np.random.default_rng(seed)
    damaged, targets = zip(*(distress(c, rng) for c in cubes))
    a = neighborhoods(np.stack(damaged))
    return np.stack([scores(pair, a) for pair in models]), np.stack(
        [cv.resize(t, (32, 32), interpolation=cv.INTER_AREA) for t in targets]
    )


def zone_inputs(fs, y, x):
    mean = fs.mean(0)
    base = cv.blur(mean, (3, 3))
    yy, xx = np.indices(mean.shape, dtype="f")
    return np.dstack(
        [
            mean / 10,
            fs.std(0),
            base / 10,
            cv.blur(mean, (5, 5)) / 10,
            cv.blur(mean, (9, 9)) / 10,
            base / max(1.0, base[y, x]),
            np.hypot(yy - y, xx - x) / 5,
        ]
    ).astype("f")


def zone_train(data, targets, seed):
    pos, neg = [], []
    for fs, m in zip(data.transpose(1, 0, 2, 3), targets, strict=True):
        _, y, x = strongest(fs.mean(0), 3)
        feat = zone_inputs(fs, y, x)
        sel = feat[:, :, -1] < 2
        if np.max(m[max(y - 2, 0) : y + 3, max(x - 2, 0) : x + 3]) < 0.3:
            continue
        pos.append(feat[sel & (m > 0.4)])
        neg.append(feat[sel & (m < 0.2)])
    if not pos or not any(len(p) for p in pos) or not any(len(n) for n in neg):
        return None
    return train_zone([(np.vstack(pos), np.vstack(neg))], seed)


def threshold(net, fields, targets):
    cuts = np.arange(0.2, 0.91, 0.05)
    quality = []
    for fs, m in zip(fields.transpose(1, 0, 2, 3), targets, strict=True):
        _, y, x = strongest(fs.mean(0), 3)
        if m[y - 2 : y + 3, x - 2 : x + 3].max() < 0.3:
            continue
        p = cv.blur(zone_response(zone_inputs(fs, y, x), net), (3, 3))
        truth = m > 0.4
        mask = p[None] > cuts[:, None, None]
        quality.append(
            2 * (mask & truth).sum((1, 2)) / (truth.sum() + mask.sum((1, 2))).clip(1)
        )
    return float(cuts[np.mean(quality, 0).argmax()]) if quality else 0.5


def risk(points, fields, thresholds, seed):
    flags = np.array(
        [any(strongest(f, w)[0] > t for w, t in thresholds.items()) for f in fields]
    )
    return Gate.learn(points, flags, seed)


def shared_region(fs, point, radius, shape, anchor):
    _, w, (_, y, x) = anchor
    masks = [
        project(f, point, radius, shape, (cv.blur(f, (w, w))[y, x], y, x), 0.65)
        for f in fs
    ]
    return np.logical_and.reduce(masks)


def strongest_warning(fields, keep, thresholds):
    anchors = []
    for f, ok, th in zip(fields, keep, thresholds, strict=True):
        if ok:
            for w, l in th.items():
                a = strongest(f, w)
                if a[0] > l:
                    anchors.append((a[0] / max(l, 1e-8), w, a))
    return max(anchors) if anchors else None


@dataclass
class Zone:
    model: object
    models: list
    gates: list
    thresholds: list
    nets: dict
    cuts: dict

    @classmethod
    def learn(cls, train, val, *, controls=False):
        candidates = {s: Crowd.learn(train, val, s) for s in (42, 7)}
        best, _ = choose(candidates, val)
        if best is None:
            return None
        return cls.from_crowd(candidates[best], train, val, controls=controls)

    @classmethod
    def from_crowd(cls, model, train, val, *, controls=False):
        """Reuse the inventory's landmarks without selecting another detector."""
        if model is None or not len(train) or not len(val):
            return None
        groups = [
            Surround.fit(model, train, val, starts=starts)
            for starts in [((42, 7), (13, 31)), ((17, 23), (37, 53))]
        ]
        return cls.fit(groups, train, val, controls=controls)

    @classmethod
    def fit(cls, groups, train, val, *, controls=True):
        model = groups[0].model
        models = [g.predictors[k][0] for g in groups for k in ("primary", "repeat")]
        points, a = patches(train, model)
        _, b = patches(val, model)
        return cls.build(
            model,
            models,
            points,
            [scores(pair, a) for pair in models],
            [scores(pair, b) for pair in models],
            train,
            val,
            controls=controls,
        )

    @classmethod
    def build(
        cls, model, models, points, training, validation, train, val, *, controls=True
    ):
        ts = [limits(fs) for fs in [*validation, np.mean(validation, 0)]]
        gates = [
            risk(points, fs, t, seed)
            for fs, t, seed in zip(
                [*training, np.mean(training, 0)], ts, [42, 13, 42, 13, 42], strict=True
            )
        ]
        if not controls:
            return cls(model, models, gates, ts, {}, {})
        rng = np.random.default_rng(42)
        sample = np.stack(
            [
                crops(im, p, model.radius)[rng.integers(len(p) - 1)]
                for im, p in zip(train, points, strict=True)
            ]
        )
        valid = np.concatenate(
            [
                crops(im, p, model.radius)
                for im, p in zip(val, locate(model.detector, val), strict=True)
            ]
        )
        data, targets = simulate(sample, models, 42)
        check, masks = simulate(valid, models, 7)
        nets = {}
        cuts = {}
        for seed in (42, 7):
            net = zone_train(data, targets, seed)
            if net is not None:
                nets[str(seed)] = net
                cuts[str(seed)] = threshold(net, check, masks)
        return cls(model, models, gates, ts, nets, cuts)

    def methods(self):
        return [
            "mean",
            "intersection",
            "fixed",
            *self.nets,
            *["omit" + str(i) for i in range(len(self.models))],
        ]

    def predict(self, points, fields, shape, *, controls=True):
        accept = np.stack([g.accept(points[None]) for g in self.gates])
        if not controls:
            mask = np.zeros(shape, bool)
            for j, p in enumerate(points[:-1]):
                anchor = strongest_warning(
                    fields[:, j], accept[:-1, j], self.thresholds[:-1]
                )
                if anchor is not None:
                    mask |= shared_region(
                        fields[:, j], p, self.model.radius, shape, anchor
                    )
            return mask
        selected = np.vstack([points[:-1][accept[-1]], points[-1:]])
        out = {k: np.zeros(shape, bool) for k in self.methods()}
        out["mean"] = proposal(
            fields.mean(0)[accept[-1]],
            selected,
            self.model.radius,
            shape,
            self.thresholds[-1],
            -np.inf,
        )
        for j, p in enumerate(points[:-1]):
            fs = fields[:, j]
            anchor = strongest_warning(fs, accept[:-1, j], self.thresholds[:-1])
            if anchor is None:
                continue
            _, _, (_, y, x) = anchor
            out["intersection"] |= shared_region(
                fs, p, self.model.radius, shape, anchor
            )
            for i in range(len(fs)):
                use = [idx for idx in range(len(fs)) if idx != i]
                alt = strongest_warning(
                    fs[use], accept[use, j], [self.thresholds[u] for u in use]
                )
                if alt is not None:
                    out["omit" + str(i)] |= shared_region(
                        fs[use], p, self.model.radius, shape, alt
                    )
            z = zone_inputs(fs, y, x)
            for key, net in self.nets.items():
                score = zone_response(z, net)
                out[key] |= project(
                    score, p, self.model.radius, shape, (1.0, y, x), self.cuts[key]
                )
                if key == "42":
                    out["fixed"] |= project(
                        score, p, self.model.radius, shape, (1.0, y, x), 0.5
                    )
        return {k: v for k, v in out.items() if v.any()}

    def options(self, im):
        points, a = patches([im], self.model)
        return self.predict(
            points[0], np.stack([scores(pair, a) for pair in self.models]), im.shape[:2]
        )

    def refine(self, im, previous):
        if previous.any():
            return previous
        points, a = patches([im], self.model)
        fields = np.stack([scores(pair, a) for pair in self.models])
        return self.predict(points[0], fields, im.shape[:2], controls=False)
