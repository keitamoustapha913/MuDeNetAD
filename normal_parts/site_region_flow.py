"""Condition one texture model on region identities inferred from healthy images."""

from itertools import chain

import cv2 as cv
import numpy as np
import torch
from scipy.cluster.vq import kmeans2

from . import site_gap_context as gaps
from . import site_item_density as density
from . import site_set_completion as sets
from .data import load_normals, read

POLICIES = ("local_limit", "region_interior", "region_agreement")
GROUPS = 8
WINDOW = np.ones((5, 5), "B")


def patches(image):
    return density.descriptors(image)[4::8, 4::8].copy()


def regions(bank):
    stats = np.concatenate([bank.mean(0), bank.std(0)], -1).reshape(-1, 36)
    x = (stats - stats.mean(0)) / stats.std(0).clip(1e-5)
    _, ids = kmeans2(x, GROUPS, iter=30, minit="++", seed=42)
    return ids.reshape(bank.shape[1:3]).astype("B")


def interior(ids):
    return cv.erode(ids, WINDOW) == cv.dilate(ids, WINDOW)


def fit(bank, ids, seed):
    mask = interior(ids)
    context = torch.eye(GROUPS)[ids[mask].astype("i")]
    model, mean, sd = density.fit(bank[:, mask], seed, context=context)

    @torch.no_grad()
    def predict(row):
        field = np.zeros(mask.shape, "f")
        values = (torch.from_numpy(row[mask]) - mean) / sd
        field[mask] = model(values, context).numpy()
        return cv.blur(np.sqrt(field.clip(0)), WINDOW.shape) * mask

    return predict


def calibrate(scores, ids):
    high = np.zeros(GROUPS, "f")
    for score in scores:
        np.maximum.at(high, ids, score)
    return high[ids].clip(1e-6)


def proposals(first, second, valid, shape):
    for field in (first, np.minimum(first, second)):
        score = field * valid
        if score.max() <= 1:
            yield None
            continue
        full = cv.resize(field, shape[::-1])
        anchor = cv.resize(score, shape[::-1]).argmax()
        _, labels = cv.connectedComponents((full > 0.4 * full.flat[anchor]).astype("B"))
        yield labels == labels.flat[anchor]


def inspect(root, paths, areas, seed):
    train = load_normals(root / "train/good")
    group = sets.discover(train)
    if group is None or next(iter(gaps.regions(train, group)), None) is None:
        return
    bank = np.stack([patches(im) for im in train[::4]])
    if bank.shape[1] * bank.shape[2] < GROUPS:
        return
    ids = regions(bank)
    mask = interior(ids)
    valid = cv.erode(
        mask.astype("B"), WINDOW, borderType=cv.BORDER_CONSTANT, borderValue=0
    )
    if not valid.any() or mask.sum() * len(bank) < 2:
        return
    models = [fit(bank, ids, k) for k in (seed, seed + 1)]
    held = (im for i, im in enumerate(train) if i % 4)
    normals = chain(held, load_normals(root / "validation/good"))
    samples = [patches(im) for im in normals]
    limits = [calibrate(map(model, samples), ids) for model in models]
    for path, area in zip(paths, areas, strict=True):
        if area:
            yield None, None
            continue
        image = read(path)
        row = patches(image)
        fields = [
            model(row) / limit for model, limit in zip(models, limits, strict=True)
        ]
        yield tuple(proposals(*fields, valid, image.shape[:2]))
