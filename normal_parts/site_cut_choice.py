"""Estimate the Dice gain from enlarging a detected cut on simulated validation edits."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import site_radial_cut as radial


def candidates(raw, extra, score):
    return (
        radial.connected(raw, score),
        radial.connected(raw, score, 0.1),
        radial.connected(np.maximum(raw, extra), score),
    )


def describe(raw, extra, masks):
    original, low, faded = masks
    stats = []
    for region in (original, low & ~original, faded & ~original):
        stats.append(region.sum() / max(1, original.sum()))
        for response in (raw, extra):
            values = response[region]
            stats.extend((values.mean(), values.std()) if values.size else (0, 0))
    return np.array(stats)


def examples(model, parts, fade, seed):
    rng = np.random.default_rng(seed)
    edits = [radial.simulate(strip, rng, full=True, fade=fade) for strip in parts]
    images = [im for im, _ in edits]
    maps = radial.fields(model.base.net, images)
    refined = radial.fields(model.net, images)
    for (_, target), raw, extra in zip(edits, maps, refined, strict=True):
        truth = cv.resize(target, (180, 36), interpolation=cv.INTER_AREA) > 0.5
        score = radial.responses(raw)[model.base.offset]
        masks = candidates(raw, extra, score)
        active = score.max() > model.limits[model.base.offset] and masks[0].any()
        dice = np.array(
            [
                200 * (mask & truth).sum() / max(1, mask.sum() + truth.sum())
                for mask in masks
            ]
        )
        yield truth.any(), active, describe(raw, extra, masks), dice


@dataclass
class Choice:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray

    @classmethod
    def fit(cls, x, dice):
        mean = x.mean(0)
        scale = x.std(0).clip(min=0.01)
        z = np.column_stack(((x - mean) / scale, np.ones(len(x))))
        penalty = np.eye(z.shape[1]) * 10
        penalty[-1, -1] = 0
        weights = np.linalg.solve(z.T @ z + penalty, z.T @ (dice - dice[:, :1]))
        return cls(mean, scale, weights)

    @classmethod
    def learn(cls, model, parts):
        rows = [
            (features, dice)
            for fade in (0, 4)
            for positive, active, features, dice in examples(model, parts, fade, 83)
            if active and positive
        ]
        if not rows:
            return None
        return cls.fit(*[np.stack(v) for v in zip(*rows, strict=True)])

    def choose(self, features):
        return int(
            (np.r_[(features - self.mean) / self.scale, 1] @ self.weights).argmax()
        )
