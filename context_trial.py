"""Estimate gap localization quality from withheld intact images and simulated damage."""

import cv2 as cv
import numpy as np

from context_density import project
from context_gap import reduce_gray
from context_gap_vote import expand


def practice(image, threshold, rng, boundary):
    small = reduce_gray(image)
    surface = small > threshold
    inside = project(surface, image.shape[:2])
    if not surface.any() or surface.all():
        return None
    depth = cv.distanceTransform(surface.astype("uint8"), cv.DIST_L2, 5)
    region = (depth > 0) & (depth <= 2) if boundary else depth > 8
    if not region.any():
        return None
    y, x = np.argwhere(region)[rng.integers(region.sum())]
    h, w = inside.shape
    center = np.array([(x + 0.5) * w / small.shape[1], (y + 0.5) * h / small.shape[0]])
    angles = np.arange(12) * np.pi / 6
    radii = rng.uniform(0.65, 1.35, 12)
    points = center + np.stack([np.cos(angles), np.sin(angles)], 1) * radii[
        :, None
    ] * rng.uniform(14, 48, 2)
    cut = np.zeros((h, w), "uint8")
    cv.fillPoly(cut, [np.rint(points).astype("i")], 1)
    target = inside & (cut > 0)
    if not target.any():
        return None
    outside = image[~inside]
    out = image.copy()
    out[target] = outside[rng.integers(len(outside), size=int(target.sum()))]
    return out, target


def dice(mask, target):
    return float(2 * (mask & target).sum() / (mask.sum() + target.sum()))


def trial(model, holdout):
    rng = np.random.default_rng(2027)
    results = {}
    for image in holdout:
        for name, boundary in [("interior", False), ("edge", True)]:
            pair = practice(image, model.threshold, rng, boundary)
            if pair is None:
                continue
            im, target = pair
            predictions = dict(model.options(im))
            for method in model.limits:
                mask = predictions.get(method)
                for radius in (0, 2, 4, 8):
                    score = 0.0 if mask is None else dice(expand(mask, radius), target)
                    results.setdefault((name, method, radius), []).append(score)
    return {
        f"{name}_{method}_{r}": [len(v), sum(x > 0 for x in v), float(np.mean(v))]
        for (name, method, r), v in results.items()
    }


def select(results):
    # Score the weaker of the two placement tests. Abstain on poor overlap.
    candidates = []
    for key, (_, _, score) in results.items():
        if not key.startswith("edge_"):
            continue
        _, method, radius = key.split("_")
        other = results.get(f"interior_{method}_{radius}")
        if other:
            candidates.append((min(score, other[2]), method, int(radius)))
    best = max(candidates, default=None)
    return best if best and best[0] > 0.5 else None


def stable_choice(trials):
    """Require the same option to work across training starts and intact controls."""
    if not trials:
        return None
    joint = {}
    for key in set.intersection(*(set(stats) for stats, _ in trials)):
        method = key.split("_")[1]
        if all(not alerts[method] for _, alerts in trials):
            joint[key] = [None, None, min(stats[key][2] for stats, _ in trials)]
    return select(joint)


def penalized(trials):
    """Discount false alarms and small samples before choosing a common method."""
    if not trials:
        return None
    joint = {}
    for key in set.intersection(*(set(stats) for stats, _, _ in trials)):
        method = key.split("_")[1]
        scores = []
        for stats, alerts, count in trials:
            n, _, value = stats[key]
            if n <= 0 or count <= 0:
                return None
            scores.append(
                value - len(alerts[method]) / count - np.sqrt(np.log(20) / (2 * n))
            )
        joint[key] = [None, None, float(min(scores))]
    return select(joint)


def intact(model, images):
    flags = {name: [] for name in model.limits}
    for i, im in enumerate(images):
        for name, _ in model.options(im):
            flags[name].append(i)
    return flags


class TrialReview:
    """Choose one strategy using only healthy data. Abstain if none qualifies."""

    @classmethod
    def learn(cls, images, validation, seeds=(42, 7)):
        from context_gap_vote import VoteReview

        holdout = images[1::6]
        models = []
        trials = []
        for seed in seeds:
            model = VoteReview.learn(images, validation, seed)
            if model is None:
                return None
            models.append(model)
            trials.append((trial(model, holdout), intact(model, holdout), len(holdout)))
        choice = penalized(trials)
        if choice is None:
            return None
        obj = cls()
        obj.models = models
        obj.choice = choice
        return obj

    def refine(self, image, prior, index=0):
        if prior.any():
            return prior
        _, name, radius = self.choice
        mask = dict(self.models[index].options(image)).get(name)
        return prior if mask is None else expand(mask, radius)
