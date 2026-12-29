"""Cross-product outlines for unusual local color averages."""

import cv2 as cv
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from .site_palette_transfer import connected, fit

SIZES = (7, 17)
METHODS = (
    "spread",
    "fine_only",
    "coincident",
    "scrambled",
    "held_out",
    "pooled_patch",
    "expanded",
)


def indices(im, k):
    """Use finer resolution for channel differences than for brightness."""
    b, g, r = cv.split(cv.blur(im.astype("f"), (k, k))[1::3, 1::3])
    red = (32 + (r - b) // 2).clip(0, 63)
    green = (24 + (g - (r + b) * 0.5) // 1).clip(0, 47)
    return ((g // 4) * 64 + red).astype("i") * 48 + green.astype("i")


def distances(train, k):
    unseen = np.ones(64 * 64 * 48, bool)
    for im in train:
        unseen[indices(im, k)] = False
    return distance_transform_edt(unseen.reshape(64, 64, 48)).astype("f").ravel()


def fields(banks, im):
    return np.stack(
        [bank[indices(im, k)] for bank, k in zip(banks, SIZES, strict=True)], 2
    )


def calibrate(banks, val):
    maxima = [cv.blur(fields(banks, im), (5, 5)).max((0, 1)) for im in val]
    return np.maximum(np.max(maxima, 0) * 1.3, 1.75)


def peak(field, limits, *, fine=False):
    ratio = cv.blur(field, (5, 5)) / limits
    score = ratio[:, :, 0] if fine else ratio.min(2)
    if score.max() <= 1:
        return None
    return np.unravel_index(score.argmax(), score.shape)


def features(field):
    x = np.dstack([field, cv.blur(field, (3, 3)), cv.blur(field[:, :, 0], (7, 7))])
    return np.dstack([np.log1p(x), x / np.maximum(x.max((0, 1)), 0.01)])


def samples(train, banks, limits, seed, count=240):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:96, :96]
    rows = []
    for _ in range(count):
        im = train[rng.integers(len(train))]
        i, j = rng.integers([0, 0], np.array(im.shape[:2]) - 95)
        crop = im[i : i + 96, j : j + 96]
        ry, rx = rng.uniform(5, 35, 2)
        cy, cx = rng.uniform(32, 64, 2)
        target = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1
        alpha = cv.GaussianBlur(target.astype("f"), (0, 0), rng.uniform(0.4, 4))
        edit = np.clip(
            crop + alpha[:, :, None] * rng.normal(size=3) * rng.uniform(4, 38), 0, 255
        ).astype("B")
        field = fields(banks, edit)
        if peak(field, limits) is None:
            continue
        take = rng.choice(field.shape[0] * field.shape[1], 256, replace=False)
        rows.append(
            np.column_stack(
                [
                    features(field).reshape(-1, 10)[take],
                    target[1::3, 1::3].ravel()[take],
                ]
            )
        )
    return np.vstack(rows) if rows else np.empty((0, 11), "f")


@torch.no_grad()
def proposals(field, limits, nets, shape):
    def resize(mask):
        return (
            cv.resize(mask.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST) > 0
        )

    smooth = cv.blur(field[:, :, 0], (3, 3))
    result = {}
    for key in ("fine_only", "coincident"):
        pos = peak(field, limits, fine=key == "fine_only")
        if pos is None:
            continue
        result[key] = resize(connected(smooth > 0.2 * smooth[pos], pos))
    if pos is not None:
        x = torch.from_numpy(features(field))
        for key, net in nets.items():
            logits = net(x)[:, :, 0].numpy()
            mask = logits > 0
            result[key] = resize(connected(mask, pos))
            if key == "pooled_patch":
                result["expanded"] = resize(connected(logits > -np.log(9), pos))
    return result


def networks(data, root, seed):
    other = [a for r, a in data.items() if r != root and len(a)]
    result = {}
    if other:
        result["held_out"] = fit(np.vstack(other), seed)
    return result


def evaluate(root, previous, banks, limits, nets):
    from localization_metrics import load_mask

    from .data import read

    paths = sorted(root.glob("test/*/*.png"))
    result = {}
    for seed, methods in previous.items():
        prior = methods["spread"]
        records = {key: list(prior) for key in METHODS}
        for i, (path, row) in enumerate(zip(paths, prior, strict=True)):
            if row[2]:
                continue
            image = read(path)
            shape = image.shape[:2]
            masks = proposals(fields(banks, image), limits, nets[seed], shape)
            if not masks:
                continue
            target = (
                np.zeros(shape, bool)
                if row[0]
                else load_mask(root, path.parent.name, path, shape)
            )
            for name, mask in masks.items():
                records[name][i] = (*row[:2], mask.sum(), row[3], (mask & target).sum())
        result[seed] = records
    return result


def extend(previous, *, capture=None):
    from .data import load_normals

    models = {}
    data = {}
    for root, results in previous.items():
        train = load_normals(root / "train/good")
        val = load_normals(root / "validation/good")
        banks = [distances(train[::3], k) for k in SIZES]
        limits = calibrate(banks, val)
        models[root] = banks, limits
        for seed in results:
            data.setdefault(seed, {})[root] = samples(train, banks, limits, seed)
        del train, val
    shared = {}
    for seed, groups in data.items():
        rows = np.vstack(list(groups.values()))
        shared[seed] = (
            {
                "scrambled": fit(rows, seed, shuffle=True),
                "pooled_patch": fit(rows, seed),
            }
            if len(rows)
            else {}
        )
    result = {}
    for root, results in previous.items():
        nets = {s: {**shared[s], **networks(data[s], root, s)} for s in results}
        if capture is not None:
            capture[root] = (*models[root], nets)
        result[root] = evaluate(root, results, *models[root], nets)
    return result
