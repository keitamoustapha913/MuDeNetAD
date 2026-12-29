"""Predict missing surface pixels from simulated occlusions of healthy images."""

import cv2 as cv
import numpy as np

from .site_transition import convfit

METHODS = ("direction_review", "direct_loss", "missing_surface")


def features(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    return cv.merge([-gray, cv.absdiff(gray, cv.blur(gray, (15, 15)))])


def fit(train):
    maximum = features(train[0])
    for image in train[1:]:
        np.maximum(maximum, features(image), out=maximum)
    return cv.dilate(maximum, np.ones((7, 7), "B"))


def evidence(image, model):
    excess = np.maximum(features(image) - model, 0)
    return cv.blur(excess, (9, 9))


def calibrate(validation, model):
    peaks = [evidence(im, model).reshape(-1, 2).max(0) for im in validation]
    return np.maximum(1, np.max(peaks, axis=0))


def propose(image, model, limits):
    dark, contrast = cv.split(evidence(image, model))
    joint = (dark / limits[0]) * (contrast / limits[1])
    if joint.max() > 1:
        return np.unravel_index(joint.argmax(), joint.shape)


def planes(gray, reference):
    return (
        np.stack(
            [
                gray,
                reference,
                np.maximum(reference - gray, 0),
                cv.absdiff(gray, cv.blur(gray, (9, 9))),
            ]
        )
        / 255
    )


def synthetic(train, reference, seed, count=384):
    rng = np.random.default_rng(seed)
    data = []
    for i in rng.integers(len(train), size=count):
        y, x = rng.integers(0, np.array(reference.shape) - 47)
        ref = reference[y : y + 48, x : x + 48]
        gray = cv.cvtColor(train[i, y : y + 48, x : x + 48], cv.COLOR_BGR2GRAY).astype(
            "f"
        )
        mark = np.zeros_like(gray)
        center = tuple(rng.integers(8, 40, size=2))
        axes = (int(rng.integers(4, 20)), int(rng.integers(3, 10)))
        cv.ellipse(mark, center, axes, float(rng.uniform(0, 180)), 0, 360, 1, -1)
        level = rng.uniform(0, 80)
        change = mark * np.maximum(gray - level, 0)
        edited = gray - cv.GaussianBlur(change, (3, 3), 0.6)
        data.append(np.concatenate([planes(edited, ref), (change > 60)[None]]))
    return np.stack(data)


def outline(image, reference, point, network=None):
    import torch

    gray = -features(image)[:, :, 0]
    x = planes(gray, reference)
    if network is None:
        mask = x[2] > 60 / 255
    else:
        with torch.no_grad():
            mask = network(torch.from_numpy(x[None]))[0, 0].numpy() > 0
    _, labels = cv.connectedComponents(mask.astype("B"))
    return mask & (labels == labels[point])


def extend(root, previous):
    from localization_metrics import load_mask

    from .data import load_normals, read

    train = load_normals(root / "train/good")
    model = fit(train)
    limits = calibrate(load_normals(root / "validation/good"), model)
    result = {
        s: {key: list(v[METHODS[0]]) for key in METHODS} for s, v in previous.items()
    }
    networks = {}
    reference = None
    for i, path in enumerate(sorted(root.glob("test/*/*.png"))):
        pending = [s for s, v in result.items() if not v[METHODS[0]][i][2]]
        if not pending:
            continue
        image = read(path)
        point = propose(image, model, limits)
        if point is None:
            continue
        if reference is None:
            reference = np.median(
                [cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in train[::10]], 0
            ).astype("f")
        for seed in pending:
            if seed not in networks:
                networks[seed] = convfit([synthetic(train, reference, seed)], seed)
            masks = [
                outline(image, reference, point, net) for net in (None, networks[seed])
            ]
            row = result[seed][METHODS[0]][i]
            shape = image.shape[:2]
            target = (
                np.zeros(shape, bool)
                if row[0]
                else load_mask(root, path.parent.name, path, shape)
            )
            for key, mask in zip(METHODS[1:], masks, strict=True):
                result[seed][key][i] = (
                    *row[:2],
                    mask.sum(),
                    row[3],
                    (mask & target).sum(),
                )
    return result
