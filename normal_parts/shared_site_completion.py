"""Estimate the appearance outside a colored component from its own silhouette."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_mobile_sites import chroma, objects


def aligned(image, cut, side):
    """Align the long axis without deciding which end is which."""
    x = chroma(image)
    _, _, labels, ids = objects((x > cut).astype("B"))
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    for i in ids:
        points = np.column_stack(np.where(labels == i))[:, ::-1] * 2 + 0.5
        center = points.mean(0)
        axis = np.linalg.eigh(np.cov(points.T))[1][:, -1]
        rotation = np.array([axis, [-axis[1], axis[0]]]).T
        matrix = np.column_stack(
            [rotation, center - rotation @ np.full(2, (side - 1) / 2)]
        )

        def sample(im, matrix=matrix):
            return cv.warpAffine(
                im,
                matrix,
                (side, side),
                flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                borderMode=cv.BORDER_REFLECT,
            )

        body = cv.resize(
            (labels == i).astype("f"), gray.shape[::-1], interpolation=cv.INTER_LINEAR
        )
        yield sample(body), sample(gray), matrix


def size(train, cut):
    areas = [area for x in train for area in objects((x > cut).astype("B"))[1]]
    return int(8 * np.ceil(np.sqrt(np.median(areas))))


def inputs(bodies):
    return torch.from_numpy(
        np.stack(
            [
                cv.resize(b, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
                for b in bodies
            ]
        )
    ).flatten(1)


def visible(gray):
    # Compare brightness with the typical local background and upper tail.
    low, high = np.percentile(gray, [50, 98])
    return gray > low + 0.18 * (high - low)


@torch.random.fork_rng(devices=[])
def fit(data, seed, steps=400):
    torch.manual_seed(seed)
    bodies, grays, _ = zip(*data, strict=True)
    b = np.stack(bodies)
    occupied = np.stack([visible(im) for im in grays])
    # Both orientations are valid PCA solutions.
    b = np.concatenate([b, b[:, ::-1, ::-1]])
    y = np.concatenate([occupied, occupied[:, ::-1, ::-1]])
    mean = y.mean(0)
    outside = cv.dilate((b.mean(0) > 0.05).astype("B"), np.ones((5, 5), "B")) == 0
    prob = mean[outside]
    if not prob.size:
        raise ValueError("No exterior area")
    region = outside & (mean > np.median(prob) + 0.5 * (prob.max() - np.median(prob)))
    if not region.any():
        raise ValueError("No recurring external signal")
    x = inputs(b)
    labels = torch.from_numpy(y[:, region].astype("f"))
    net = nn.Sequential(
        nn.Linear(x.size(1), 64),
        nn.SiLU(),
        nn.Linear(64, 32),
        nn.SiLU(),
        nn.Linear(32, labels.size(1)),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for _ in range(steps):
        ids = torch.randint(len(x), (96,))
        loss = nn.functional.binary_cross_entropy_with_logits(net(x[ids]), labels[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), region, mean[region]


@torch.no_grad()
def estimates(model, items):
    net, region, mean = model
    body, gray, _ = zip(*items, strict=True)
    expected = net(inputs(body)).sigmoid().numpy()
    actual = np.stack([visible(g) for g in gray])
    near = np.stack(
        [cv.dilate(a.astype("B"), np.ones((3, 3), "B")) > 0 for a in actual]
    )
    return (
        actual[:, region],
        near[:, region],
        {"mean": np.broadcast_to(mean, expected.shape), "neural": expected},
    )


def masks(model, items):
    if not items:
        return {}
    _, near, predictions = estimates(model, items)
    out = {}
    for method, expected in predictions.items():
        missing = expected * (~near)
        for power in (1, 4):
            scores = (missing**power).sum(1) / np.maximum(
                (expected**power).sum(1), 1e-8
            )
            out[f"{method}{power}"] = project(model[1], items, near, expected, scores)
    # The long axis has two directions. Accept a visible extension at either
    # orientation, even if the body alone predicted the opposite one.
    for name, expected in predictions.items():
        weight = expected**4
        direct = (weight * near).sum(1)
        reverse = (weight * near[:, ::-1]).sum(1)
        # Reversing the flattened, symmetric region is a half turn.
        score = 1 - np.maximum(direct, reverse) / np.maximum(weight.sum(1), 1e-8)
        out[name + "_either"] = project(model[1], items, near, expected, score)
    # Measure coverage of the more complete half, and predict direction
    # from the body alone when drawing the outline.
    left = np.where(model[1])[1] < model[1].shape[1] / 2
    coverage = np.maximum(near[:, left].mean(1), near[:, ~left].mean(1))
    for name, expected in predictions.items():
        out[name + "_half"] = project(model[1], items, near, expected, 1 - coverage)
    energy = contrast(model[1], items)
    for name, expected in predictions.items():
        out[name + "_contrast"] = project(model[1], items, near, expected, -energy)
    return out


def contrast(region, items):
    """Measure narrow bright structures against their local surroundings."""
    gray = np.stack([item[1] for item in items]).astype("f")
    # Use the learned exterior band thickness as the comparison distance.
    distance = max(1, int(region.sum(0).max()))
    y, x = np.where(region)
    up = np.maximum(y - distance, 0)
    down = np.minimum(y + distance, region.shape[0] - 1)
    response = gray[:, y, x] - 0.5 * (gray[:, up, x] + gray[:, down, x])
    # Pool across the band to allow small transverse shifts.
    columns = np.stack([response[:, x == col].max(1) for col in np.unique(x)], axis=1)
    left, right = np.split(columns, 2, axis=1)
    return np.maximum(np.median(left, 1), np.median(right, 1))


def project(region, items, near, expected, scores):
    i = scores.argmax()
    mask = np.zeros_like(region)
    mask[region] = (~near[i]) & (expected[i] > 0.5 * expected[i].max())
    mask = cv.dilate(mask.astype("B"), np.ones((3, 3), "B"))
    return float(scores[i]), mask, items[i][-1]
