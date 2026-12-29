"""Find narrow dark marks relative to healthy local texture across products."""

import cv2 as cv
import numpy as np
import torch

from .site_transition import convfit

METHODS = ("missing_surface", "direct_mark", "expanded_mark", "surface_mark")


def channels(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))
    filled = cv.morphologyEx(gray, cv.MORPH_CLOSE, kernel)
    floor = cv.erode(filled, np.ones((11, 11), "B")).astype("f") / 255
    gap = (filled - gray).astype("f")
    signal = cv.blur(gap, (5, 5)) * floor**4
    return gray, gap, signal


def fit(train):
    highest = channels(train[0])[2]
    for image in train[1:]:
        np.maximum(highest, channels(image)[2], out=highest)
    return cv.dilate(highest, np.ones((7, 7), "B")) + 2


def planes(image, reference):
    gray, gap, signal = channels(image)
    return np.stack(
        (gray / np.float32(255), gap / 64, reference / 32, signal / reference)
    )


def samples(train, reference, seed, count=128):
    rng = np.random.default_rng(seed)
    data = []
    for i in rng.integers(len(train), size=count):
        locs = rng.integers(0, np.array(reference.shape) - 47, size=(8, 2))
        y, x = max(locs, key=lambda p: train[i, p[0] + 24, p[1] + 24].sum())
        crop = train[i, y : y + 48, x : x + 48]
        if rng.random() < 0.25:
            mask = np.zeros((48, 48), "f")
        else:
            points = np.linspace(
                rng.uniform(8, 40, 2), rng.uniform(8, 40, 2), 12
            ) + rng.normal(0, 0.7, (12, 2))
            mask = np.zeros((48, 48), "f")
            cv.polylines(
                mask, [np.rint(points).astype("i")], False, 1, int(rng.integers(1, 3))
            )
            alpha = cv.GaussianBlur(mask, (5, 5), 0.7)[..., None]
            crop = (crop * (1 - alpha * rng.uniform(0.25, 0.85))).astype("B")
            mask = cv.dilate(mask, np.ones((9, 9), "B"))
        data.append(
            np.concatenate(
                [planes(crop, reference[y : y + 48, x : x + 48]), mask[None]]
            )
        )
    return np.stack(data)


def outlines(image, reference, net):
    data = planes(image, reference)
    y, x = np.unravel_index(data[3].argmax(), reference.shape)
    top, left = np.clip([y - 32, x - 32], 0, np.array(reference.shape) - 64)
    box = np.s_[top : top + 64, left : left + 64]
    patch = data[:, box[0], box[1]]
    with torch.no_grad():
        score = net(torch.from_numpy(patch[None]))[0, 0].numpy()
    direct = patch[3] > patch[3].max() / 4
    expanded = cv.dilate(direct.astype("B"), np.ones((9, 9), "B"))
    _, labels = cv.connectedComponents((score > 0).astype("B"))
    # The five-pixel average can peak just outside a narrow line.
    nearby = cv.dilate((score > 0).astype("B"), np.ones((5, 5), "B"))
    if nearby[y - top, x - left]:
        yy, xx = np.nonzero(labels)
        j = np.argmin((yy + top - y) ** 2 + (xx + left - x) ** 2)
        learned = labels == labels[yy[j], xx[j]]
    else:
        learned = np.zeros_like(score, bool)
    for local in (direct, expanded, learned):
        mask = np.zeros(reference.shape, bool)
        mask[box] = local
        yield mask


def calibrate(train, validation):
    partial = fit(train[::2])
    held = max((channels(im)[2] / partial).max() for im in train[1::2])
    reference = fit(train)
    limit = max((channels(im)[2] / reference).max() for im in validation)
    return reference, max(held, limit)


def extend(previous):
    from localization_metrics import load_mask

    from .data import load_normals, read

    result = {
        r: {s: {key: list(v[METHODS[0]]) for key in METHODS} for s, v in rows.items()}
        for r, rows in previous.items()
    }
    groups = {42: [], 7: []}
    candidates = []
    for root, rows in result.items():
        train = load_normals(root / "train/good")
        reference, limit = calibrate(train, load_normals(root / "validation/good"))
        for seed, group in groups.items():
            group.append(samples(train, reference, seed))
        for i, path in enumerate(sorted(root.glob("test/*/*.png"))):
            if all(v[METHODS[0]][i][2] for v in rows.values()):
                continue
            image = read(path)
            if (channels(image)[2] / reference).max() > limit:
                candidates.append((root, i, path, image, reference))
    for seed, group in groups.items():
        net = convfit(group, seed)
        for root, i, path, image, reference in candidates:
            rows = result[root][seed]
            row = rows[METHODS[0]][i]
            if row[2]:
                continue
            masks = list(outlines(image, reference, net))
            shape = image.shape[:2]
            target = (
                np.zeros(shape, bool)
                if row[0]
                else load_mask(root, path.parent.name, path, shape)
            )
            for key, mask in zip(METHODS[1:], masks, strict=True):
                rows[key][i] = (*row[:2], mask.sum(), row[3], (mask & target).sum())
    return result
