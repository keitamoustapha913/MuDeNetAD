"""Compare neural surface proposals to nearby features on normal products."""

import cv2 as cv
import numpy as np
import torch

from .flank import features
from .flank_pair import Adjusted, candidates


@torch.no_grad()
def encode(net, image):
    x = torch.from_numpy(features(image)[None]).permute(0, 3, 1, 2).float() / 128 - 1
    return net.first(x)[0].permute(1, 2, 0).contiguous().numpy()


def distance(field, mask, bank):
    # At most 32 positions in scan order, sampled evenly across the footprint.
    y, x = np.nonzero(
        cv.resize(
            mask.astype("uint8"), field.shape[1::-1], interpolation=cv.INTER_NEAREST
        )
    )
    if not len(y):
        return [0.0, 0.0]
    idx = np.linspace(0, len(y) - 1, min(32, len(y)), dtype=int)
    y, x = y[idx], x[idx]
    query = field[y, x]
    nearest = np.full(len(y), np.inf)
    fixed = nearest.copy()
    for ref in bank:
        fixed = np.minimum(fixed, ((ref[y, x] - query) ** 2).sum(1))
        for i, (r, c) in enumerate(zip(y, x, strict=True)):
            nearby = ref[max(0, r - 16) : r + 17, max(0, c - 16) : c + 17].reshape(
                -1, query.shape[1]
            )
            delta = cv.batchDistance(
                query[i : i + 1],
                np.ascontiguousarray(nearby),
                cv.CV_32F,
                normType=cv.NORM_L2SQR,
                K=1,
            )[0]
            nearest[i] = min(nearest[i], float(delta[0, 0]))
    return [float(np.sqrt(v).mean()) for v in (nearest, fixed)]


def prepare(nets, train):
    models = [Adjusted(net, train) for net in nets]
    bank = [encode(nets[0], image) for image in train]
    return models, bank


def score(models, bank, im, limits):
    ratios, union, common = candidates(models, im, limits)
    d = distance(encode(models[0].net, im), union, bank)
    return ratios, union, common, d


def limits(cal):
    values = np.asarray(cal)
    if (
        values.ndim != 2
        or values.shape[1] != 2
        or not len(values)
        or not np.isfinite(values).all()
        or np.any(values < 0)
    ):
        raise ValueError("Invalid feature calibration")
    return values.max(axis=0)


def accept(dist, cut, mode="nearby"):
    match mode:
        case "nearby":
            return dist[0] > cut[0]
        case "fixed":
            return dist[1] > cut[1]
        case "either":
            return True
        case _:
            raise ValueError(mode)


def predict(models, bank, cuts, cut, image, prior):
    if prior.any():
        return prior
    ratios, union, common = candidates(models, image, cuts)
    if not common.any() or max(ratios) <= 1:
        return prior
    dist = distance(encode(models[0].net, image), union, bank)
    return union if accept(dist, cut) else prior
