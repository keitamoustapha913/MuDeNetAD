"""Use intact free tips to localize missing attachments on shortened parts."""

import cv2 as cv
import numpy as np

from . import site_end_roles as roles
from . import site_free_ends as ends
from . import site_shaft_context as context
from .data import load_normals, read

POLICIES = ("shaft_context", "shaft_rank", "free_tip_review")


def capture(options, ambiguous):
    for i, (both, chosen) in enumerate(options):
        if both is not None and np.array_equal(both, chosen):
            ambiguous[i] = int(both.sum())
        yield both, chosen


def describe(patches):
    # Include the transition from background to shaft at the center column.
    gray = patches[..., 12:37, 32:60, :].mean(-1).astype("f")
    return np.stack(
        [
            cv.resize(t, (14, 9), interpolation=cv.INTER_AREA)
            for t in gray.reshape(-1, 25, 28)
        ]
    ).reshape(-1, 126)


def distance(bank, samples):
    error = ((samples[:, None] - bank[None]) ** 2).mean(-1)
    return np.partition(error, 7, axis=1)[:, :8].mean(1)


def tips(images, sizes):
    return [
        patch
        for im in images
        if (pairs := ends.extent_dense.teachers(im, sizes)) is not None
        for patch in context.patches(im, pairs)[:, 1]
    ]


def calibrate(train, val, sizes):
    normal, held = tips(train, sizes), tips(val, sizes)
    if min(len(normal), len(held)) < 16:
        return None
    bank = describe(np.stack(normal))
    limit = np.percentile(distance(bank, describe(np.stack(held))), 90)
    return bank, limit


def predict(im, model, reference):
    match = ends.match(im, model)
    if match is None:
        return None, None
    pair, _, rank = match
    sizes, direction = model[:2]
    length = np.linalg.norm(pair[0] - pair[1])
    missing = min(sizes, key=lambda x: abs(x - length - direction.length)) - length
    if missing <= 0:
        return None, None

    def outline(scores):
        if scores[0] == scores[1]:
            return None
        return roles.extend(
            im.shape[:2], pair, scores.argmax(), missing, 2 * direction.radius
        )

    bank, limit = reference
    errors = distance(bank, describe(context.patches(im, pair[None])))
    # If only one end resembles a normal free tip, restore the opposite end.
    use_tip = errors.min() <= limit < errors.max()
    return outline(rank), outline(errors if use_tip else rank)


def inspect(root, paths, areas, ambiguous, seed):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    model = ends.learn(train, val, seed)
    if model is None:
        return
    reference = calibrate(train, val, model[0])
    if reference is None:
        return
    for i, (path, area) in enumerate(zip(paths, areas, strict=True)):
        if area and ambiguous.get(i) != area:
            yield None, None
        else:
            yield predict(read(path), model, reference)
