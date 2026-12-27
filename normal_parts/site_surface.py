"""Check for foreign surfaces around complete sets of stationary parts."""

import numpy as np

from .area_landmarks import learn_landmarks
from .calibrated_insert import CalibratedInsert
from .insert_outline import Outline
from .landmark_support import CenterColor
from .landmark_targets import correspondence
from .site_tip import evidence, learn


def fit_table(train, seed):
    detector = learn_landmarks(train, seed, refine=True)
    points = correspondence(np.stack([detector.locate(im)[0][:-1] for im in train]))
    radius = float(getattr(detector, "radius", 3)) * max(train.shape[1:3]) / 96
    return CenterColor.learn(train, points, radius, seed).table()


def fit_outline(train, val, seed):
    table = fit_table(train, seed)
    return Outline.learn(train, val, table, seed)


def reliable(limits):
    """Reject fits with positive mean logits over broad healthy regions."""
    return limits["high"][-1] <= 0


def select(old, area, intact, outline, narrow, method="full"):
    key = "raw" if method == "raw" else "prefer"
    if outline.get(key, 0):
        return key
    if not intact or method in ("raw", "prefer"):
        return None
    if old and old <= 1.5 * area and method != "unprotected":
        return None
    if min(
        narrow.get("chosen_3", 0), narrow.get("chosen_7", 0)
    ) > area / 2 and narrow.get("fixed_7", 0):
        return "fixed_7"
    if old and method == "full":
        return "clear"
    return None


def inspect(train, val, photos, prior, seed):
    fit = learn(train, val)
    if fit is not None:
        outline = fit_outline(train, val, seed)
        narrow = CalibratedInsert.learn(train, val, seed)
    for im, old in zip(photos, prior, strict=True):
        if fit is None or outline is None:
            yield old
            continue
        masks = outline.masks(im)
        intact = reliable(narrow.limits) and evidence(fit, im) is not None
        thin = narrow.masks(im) if intact else {}
        choice = select(
            old.sum(),
            fit[-1],
            intact,
            {k: v.sum() for k, v in masks.items()},
            {k: v.sum() for k, v in thin.items()},
        )
        if choice == "clear":
            yield np.zeros_like(old)
        elif choice == "fixed_7":
            yield thin[choice]
        elif choice is not None:
            yield masks[choice]
        else:
            yield old
