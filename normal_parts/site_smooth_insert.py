"""Recognize smooth insertions from intact and fragmented parallel edges."""

import cv2 as cv
import numpy as np

from . import extent_dense, extent_sets, site_strip

METHODS = ("ranked_end", "single_pair", "joined_core", "joined_extent")


def support(train):
    sizes = extent_sets.modes([extent_sets.proposals(im) for im in train[::8]])
    if len(sizes) != 2:
        return None
    points = [
        q.reshape(-1, 2)
        for im in train[::3]
        if (q := extent_dense.teachers(im, sizes)) is not None
    ]
    if len(points) < 2:
        return None
    box = cv.boundingRect(np.vstack(points).astype("f"))
    if min(box[2:]) < 80:
        return None
    return box, min(sizes)


def join(image, features, lines, minimum):
    """Pool support on nearly coincident centerlines, then resample the whole span."""
    result = features.copy()
    for i, row in enumerate(lines):
        if features[i, 0] <= minimum:
            continue
        match = (
            (np.linalg.norm(lines[:, :4] - row[:4], axis=1) < 1)
            & (abs(lines[:, 4] - row[4]) <= row[4] * 0.25)
            & (features[:, 0] > minimum)
        )
        if match.sum() < 2:
            continue
        a, b, w = row[:2], row[2:4], row[4]
        axis = b - a
        length = np.linalg.norm(axis)
        # Cap at the common edge length even when fragments overlap.
        result[i, 0] = min(length, features[match, 0].sum())
        normal = axis[::-1] * [1, -1] / length
        grid = (
            (a + b) / 2
            + np.linspace(-0.43, 0.43, 96)[:, None, None] * axis
            + np.linspace(-0.35, 0.35, 7)[None, :, None] * w * normal
        )
        z = cv.remap(
            cv.cvtColor(image, cv.COLOR_BGR2GRAY),
            grid.astype("f"),
            None,
            cv.INTER_LINEAR,
        ).astype("f")
        jitter = abs(np.diff(z, axis=0)).mean(0)
        result[i, 2:] = [z.mean(), z.std(0).mean(), jitter.mean(), jitter.min()]
    return result


def examples(images, box, radius):
    raw, joined = [], []
    for im in images:
        features, lines = site_strip.pairs(im, box)
        raw.append(features)
        joined.append(join(im, features, lines, 2.5 * radius))
    return np.concatenate(raw), np.concatenate(joined)


def learn(train, val, box, radius, seed):
    good, merged = examples(train[::3], box, radius)
    valid, checks = examples(val, box, radius)
    rng = np.random.default_rng(seed)
    fake = np.concatenate([site_strip.synth(im, box, rng) for im in train[::2]])
    model = site_strip.Strip.fit(box, radius, good, fake, valid, seed)
    if model is None:
        return None
    checks = checks[checks[:, 0] > 2.5 * radius]
    limit = max(model.limit, model.model(merged).max(), model.model(checks).max())
    return model, limit


def predict(image, area, trained, short):
    model, limit = trained
    if area > model.radius * max(model.box[2:]):
        return {}
    f, lines = site_strip.pairs(image, model.box)
    merged = join(image, f, lines, 2.5 * model.radius)
    out = {}
    for joined, rows in ((False, f), (True, merged)):
        keep = rows[:, 0] > short / 2
        if not keep.any():
            continue
        values = model.model(rows[keep])
        threshold = limit if joined else model.limit
        if area:
            threshold = max(threshold, model.replace_limit)
        if values.max() <= threshold:
            continue
        line = lines[keep][values.argmax()]
        if joined:
            out["joined_core"] = site_strip.outline(image, line, False)
            out["joined_extent"] = site_strip.outline(image, line, True)
        else:
            out["single_pair"] = site_strip.outline(image, line, True)
    return out


def extend(root, previous):
    from localization_metrics import load_mask

    from .data import load_normals, read

    result = {
        s: {key: list(rows["ranked_end"]) for key in METHODS}
        for s, rows in previous.items()
    }
    train = load_normals(root / "train/good")
    region = support(train)
    if region is None:
        return result
    box, short = region
    radius = 2 * int(short / 12)
    val = load_normals(root / "validation/good")
    paths = sorted(root.glob("test/*/*.png"))
    for s, records in result.items():
        trained = learn(train, val, box, radius, s)
        if trained is None:
            continue
        for i, (path, row) in enumerate(zip(paths, records["ranked_end"], strict=True)):
            image = read(path)
            masks = predict(image, row[2], trained, short)
            if not masks:
                continue
            target = (
                np.zeros(image.shape[:2], bool)
                if row[0]
                else load_mask(root, path.parent.name, path, image.shape[:2])
            )
            for key, mask in masks.items():
                records[key][i] = (*row[:2], mask.sum(), row[3], (mask & target).sum())
    return result
