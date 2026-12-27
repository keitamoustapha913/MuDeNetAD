"""Verify component inventory before limiting an alarm to the affected end."""

import numpy as np
from scipy.spatial.distance import cdist

from .end_profile import Profile
from .profile_inspector import CHECKS
from .site_frame import Trellis, profiles
from .site_piece import components
from .site_route import discover_route


def learn(train, val):
    route, pop, centers = discover_route(train, val)
    if route != "stationary":
        return None
    model = Profile.learn(train, val)
    if model is None:
        return None
    geom, x, v = profiles(train, val, centers)
    frame = Trellis.from_profiles(geom, x, v, 42, True)
    level = geom.cut
    area = typical_area(train, level, pop.count)
    return None if area is None else (model, frame, centers, area)


def typical_area(train, level, count):
    areas = []
    for im in train:
        sizes = components(im, level)[1][:, 4]
        if len(sizes) >= count:
            areas.extend(np.sort(sizes)[-count:])
    if not areas:
        return None
    return float(np.median(areas))


def evidence(fit, im):
    model, frame, centers, area = fit
    _, stats, points = components(im, frame.geometry.cut)
    ids = np.flatnonzero(stats[:, 4] > 0.25 * area)
    if len(ids) != len(centers):
        return None
    assigned = cdist(points[ids], centers).argmin(1)
    if len(np.unique(assigned)) != len(centers):
        return None
    sizes = stats[ids, 4] / area
    if sizes.min() < 0.75 or sizes.max() > 1.25:
        return None
    x, _ = frame.geometry.scan(im)
    if frame.flags(x[None]).any():
        return None
    return model.masks(im)


def select(available, prior, area, method="broad"):
    if available is None or (prior and (prior <= area or method == "blank")):
        return None
    return next(
        (k for k in CHECKS if available.get(k, 0) > 0),
        "clear" if method == "clear" else None,
    )


def inspect(train, val, photos, prior):
    fit = learn(train, val)
    for im, old in zip(photos, prior, strict=True):
        masks = evidence(fit, im) if fit is not None else None
        if masks is None:
            yield old
            continue
        choice = select(
            {k: int(m.sum()) for k, m in masks.items()}, int(old.sum()), fit[-1]
        )
        yield old if choice is None else masks[choice]
