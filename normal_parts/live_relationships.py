"""Learn associations between attachment rows and transitions within materials."""

import cv2 as cv
import numpy as np

from . import material_transition as boundary
from . import row_partner as partner
from . import texture_occupancy as occupancy
from .area_landmarks import thumbnail
from .live_grid import restore


def fit_partners(train, valid, seed):
    found = partner.orientation(np.stack([thumbnail(im) for im in train]))
    if found is None:
        return None
    turn, rate = found

    def load(image):
        im = cv.resize(np.rot90(image, turn), (320, 160), interpolation=cv.INTER_AREA)
        return (
            im,
            partner.measure(im, np.rot90(thumbnail(image), turn)),
            image.shape[:2],
        )

    fitted = partner.fit_normal(
        turn, rate, [load(im) for im in train], load, valid, seeds=(seed,)
    )
    if fitted is None:
        return None
    example, nets, mapping, interval, params, _, thickness, _, regressors, records = (
        fitted
    )
    key = str(seed)

    def predict(image, prior):
        item = example(image)
        if item is None:
            return prior
        pts, obs, shape, views = item
        conflict = partner.conflict(partner.predict(nets[key], pts), mapping)
        if not conflict or conflict[0] <= records[key]["limit"]:
            return prior
        paths = conflict[1]
        n = len(pts[0][0])
        bounds = [
            partner.path_quantiles.limits(regressors[key], n, i)
            + np.array([[-thickness / 2], [thickness / 2]])
            for i, _ in paths
        ]
        mask = partner.path_quantiles.outline(obs, pts, paths, bounds)
        if interval:
            mask |= partner.ports(views, pts, paths, interval, params[0])
        return restore(np.rot90(mask, -turn), shape)

    return predict


def fit_boundary(samples, valid, region, seed):
    axis = boundary.discover_axis(samples, region)
    if axis is None:
        return None
    turn, inside, cuts = axis
    oriented = np.rot90(region, turn)
    train = np.rot90(samples, turn, axes=(1, 2))
    net = boundary.fit(train, inside, cuts, seed)

    def locate(view):
        return int(boundary.profile(net, view, inside).argmax())

    limits = boundary.calibrate(
        np.array([locate(a) for a in train]),
        [locate(np.rot90(occupancy.texture(im), turn)) for im in valid],
    )

    def predict(image, prior):
        cut = locate(np.rot90(occupancy.texture(image), turn))
        result = boundary.propose(cut, limits, oriented, turn, prior.shape)
        return prior if result is None else result[1][0]

    return predict


def fit_materials(train, valid, seed):
    samples = np.stack([occupancy.texture(im) for im in train])
    region = occupancy.discover(samples)
    if region is None:
        return None
    net = occupancy.fit(seed, region, train[::4])

    def visible(image):
        return occupancy.visible(net, occupancy.features(image))

    def batch(images):
        return np.stack([visible(im) for im in images])

    _, ref = occupancy.calibrate(region, batch(train), batch(valid))
    transition = fit_boundary(samples, valid, region, seed)
    if ref is None and transition is None:
        return None

    def predict(image, prior):
        if prior.any():
            return prior
        if ref is not None:
            view = visible(image)
            if (~view[ref[0]]).mean() > 1.5 * ref[-1]:
                prior = tuple(occupancy.connected(view, ref[0], prior.shape))[-1]
        if transition is not None and not prior.any():
            prior = transition(image, prior)
        return prior

    return predict
