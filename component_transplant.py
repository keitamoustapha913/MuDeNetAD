"""Learn foreign shapes from healthy components transplanted across collections."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from normal_parts import material_regions as regions
from normal_parts.live_grid import shrink


def cutouts(images):
    bank = []
    for image in images:
        _, binary = cv.threshold(np.ptp(image, axis=2), 0, 1, cv.THRESH_OTSU)
        _, ids, stats, _ = cv.connectedComponentsWithStats(binary)
        if len(stats) < 2:
            continue
        typical = np.median(np.sort(stats[1:, 4])[-min(8, len(stats) - 1) :])
        for j, (x, y, w, h, area) in enumerate(stats[1:], 1):
            if area < typical / 2 or area > 2 * typical or min(w, h) < 4:
                continue
            crop = image[y : y + h, x : x + w]
            alpha = (ids[y : y + h, x : x + w] == j).astype("f")
            g = cv.cvtColor(crop, cv.COLOR_BGR2GRAY).astype("f")
            bank.append(np.dstack((g * alpha, alpha)))
    return bank


def layout(train):
    labels = regions.discover(
        np.stack([regions.features(regions.thumbnail(im)) for im in train])
    )
    if labels is None:
        return None
    return cv.resize(
        labels.astype("B"),
        shrink(train[0]).shape[1::-1],
        interpolation=cv.INTER_NEAREST,
    )


def insert(tile, donor, rng):
    n = len(tile)
    h, w = donor.shape[:2]
    matrix = cv.getRotationMatrix2D(
        (w / 2, h / 2), float(rng.uniform(0, 360)), rng.uniform(14, 27) / max(h, w)
    )
    matrix[:, 2] += rng.uniform(0.35, 0.65, 2) * n - [w / 2, h / 2]
    gray, alpha = cv.warpAffine(donor, matrix, (n, n), flags=cv.INTER_LINEAR).transpose(
        2, 0, 1
    )
    color = rng.uniform(120, 230) + rng.normal(0, 22, 3)
    scale = rng.uniform(0.4, 1.3)
    change = (gray - alpha * donor[:, :, 0].sum() / donor[:, :, 1].sum())[
        :, :, None
    ] * scale
    delta = change + (color - tile) * alpha[:, :, None]
    return np.uint8(
        np.clip(tile + cv.GaussianBlur(delta, (3, 3), rng.uniform(0.25, 0.7)), 0, 255)
    ), alpha


def tensor(x):
    gray = torch.from_numpy(
        np.stack([cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in x])
    ).float()[:, None]
    return torch.cat(
        [
            (gray - 128) / 64,
            (gray - F.avg_pool2d(gray, 5, 1, 2, count_include_pad=False)) / 24,
            (gray - F.avg_pool2d(gray, 13, 1, 6, count_include_pad=False)) / 40,
        ],
        dim=1,
    )


@torch.random.fork_rng(devices=[])
def fit(train, labels, bank, seed, steps=900):
    if not len(bank):
        raise ValueError("No eligible donor components")
    if (
        len(train) == 0
        or labels.shape != train.shape[1:3]
        or not labels[24:-24, 24:-24].any()
    ):
        raise ValueError("Expected training images with an interior material region")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = nn.Sequential(
        nn.Conv2d(3, 12, 5, padding=2),
        nn.BatchNorm2d(12),
        nn.SiLU(),
        nn.Conv2d(12, 16, 3, padding=1),
        nn.BatchNorm2d(16),
        nn.SiLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 24, 3, padding=1),
        nn.BatchNorm2d(24),
        nn.SiLU(),
        nn.Conv2d(24, 24, 3, padding=1),
        nn.BatchNorm2d(24),
        nn.SiLU(),
        nn.Conv2d(24, 16, 3, padding=1),
        nn.BatchNorm2d(16),
        nn.SiLU(),
        nn.Conv2d(16, 1, 1),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    coords = np.argwhere(labels[24:-24, 24:-24] > 0)
    for _ in range(steps):
        xs = []
        ys = []
        for i in range(12):
            y, x = coords[rng.integers(len(coords))]
            tile = train[rng.integers(len(train)), y : y + 48, x : x + 48]
            if i < 9:
                tile, alpha = insert(tile, bank[rng.integers(len(bank))], rng)
            else:
                alpha = np.zeros((48, 48), "f")
            xs.append(tile)
            ys.append(alpha)
        logits = model(tensor(np.stack(xs)))
        truth = F.avg_pool2d(torch.from_numpy(np.stack(ys))[:, None], 2)
        loss = F.binary_cross_entropy_with_logits(
            logits, truth, pos_weight=torch.tensor(5.0)
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


@torch.no_grad()
def fields(net, images):
    return np.concatenate(
        [net(tensor(images[i : i + 8]))[:, 0].numpy() for i in range(0, len(images), 8)]
    )


def peak(field, labels):
    active = cv.resize(labels, field.shape[::-1], interpolation=cv.INTER_NEAREST) > 0
    score = cv.blur(field, (3, 3))
    score[~active] = -np.inf
    _, value, _, (x, y) = cv.minMaxLoc(score)
    return value, (y, x)


def outline(field, point, shape):
    _, ids = cv.connectedComponents(np.uint8(field > 0))
    if not ids[point]:
        return np.zeros(shape, bool)
    support = ids == ids[point]
    return (
        cv.resize(support.astype("f"), shape[::-1], interpolation=cv.INTER_LINEAR) > 0.5
    )
