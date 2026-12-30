"""Learn a repeated assortment within a single discovered region."""

import numpy as np

from . import area_landmarks as landmarks
from . import peak_set, site_assortment, site_crowd

POLICIES = (
    "spans",
    "validation_mix",
    "healthy_mix",
    "validation_first",
    "healthy_first",
)


def concentrated(rows, count, labels):
    """Require distinct peaks and a shared home region on training images."""
    if np.quantile(rows[:, count - 1, 2], 0.1) <= np.quantile(rows[:, count, 2], 0.9):
        return False
    xy = ((rows[:, :count, :2] + 0.5) * 32 / 96).astype(int).clip(0, 31)
    cells = labels.reshape(32, 32)[xy[..., 1], xy[..., 0]]
    return np.bincount(cells.ravel()).max() >= 0.9 * cells.size


def discover(train, labels):
    if len(train) < 18:
        return None
    samples = np.stack([landmarks.thumbnail(im) for im in train])
    features = np.stack([landmarks.features(im) for im in samples])
    proposal = landmarks.Proposal.search(features[:: len(train) // 18][:18])
    if proposal is None:
        return None
    rows = proposal.predict(features)
    if concentrated(rows, proposal.count, labels):
        return samples[::2], rows[::2], proposal
    return None


def alarms(points, errors, n, m):
    """Require exactly the expected count before testing the type mixture."""
    h = n + m
    limit = points[:h, -1, 2].max()
    complete = (points[h:, :, 2] > limit).sum(1) == points.shape[1] - 1
    cuts = np.array([errors[n:h].max(), errors[:h].max()])
    return complete[:, None] & (errors[h:, None] > cuts)


def surplus(points, errors, h):
    """Require both an unusually strong extra peak and a type imbalance."""
    typical = np.quantile(points[:h, -2, 2], 0.1)
    limit = max(typical, points[:h, -1, 2].max())
    return (points[h:, -1, 2] > limit) & (errors[h:] > errors[:h].max())


def compare(candidate, images, n, m, seed, *, include_surplus=False):
    empty = np.zeros((len(images) - n - m, 3 if include_surplus else 2, 128, 128), bool)
    if candidate is None:
        return empty
    model = landmarks.AreaNet.fit(*candidate, seed)
    if model is None:
        return empty
    points = site_crowd.locate(model, images)
    radius = round(model.radius * 128 / 96)
    vectors = np.stack(
        [
            site_crowd.interiorvec(im, row[:-1], radius)
            for im, row in zip(images, points, strict=True)
        ]
    ).astype("f")
    train = vectors[:n]
    x = (vectors - train.mean((0, 1))) / train.std((0, 1)).clip(0.01)
    fit = x[:n], x[n : n + m], seed
    net, expected, score = peak_set.analyze(*fit)
    control = peak_set.analyze(*fit, shuffled=True)[2]
    if not 0 < expected < model.count or score <= control:
        return empty
    errors = site_assortment.deviation(net, x, expected)
    part = peak_set.support((128, 128), points[:n, :-1, :2], radius)
    flags = alarms(points, errors, n, m)
    if include_surplus:
        flags = np.column_stack([flags, surplus(points, errors, n + m)])
    return flags[:, :, None, None] & part
