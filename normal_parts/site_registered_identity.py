"""Learn patch identities and register variant warnings to the observed product."""

import cv2 as cv
import numpy as np

from . import atlas, discovery
from . import site_part_vote as vote
from .site_variant_templates import averages

POLICIES = (
    "pairs",
    "detail",
    "identity",
    "registered",
    "combined",
    "confirmed",
    "guarded",
)


def translate(image, dx):
    """Shift the last spatial axis without wrapping from the opposite edge."""
    return image[:, (np.arange(image.shape[1]) - dx).clip(0, image.shape[1] - 1)]


def register(images, n):
    """Align edges across the direction separating the two components."""
    gray = np.stack([cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in images])
    edges = np.stack([abs(cv.Sobel(im, cv.CV_32F, 1, 0)) for im in gray])
    radius = images.shape[2] // 8
    reference = np.median(edges[:n], axis=0)[:, radius:-radius]
    shifts = np.array(
        [
            cv.minMaxLoc(cv.matchTemplate(im, reference, cv.TM_CCORR_NORMED))[3][0]
            - radius
            for im in edges
        ]
    )
    aligned = np.stack(
        [translate(im, -dx) for im, dx in zip(images, shifts, strict=True)]
    )
    return aligned, shifts


def identify(images, boxes, n, m, seed):
    gray = np.stack([cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in images]).astype("f")
    detail = np.stack([abs(im - cv.blur(im, (5, 5))) for im in gray])
    centers = boxes[:, :2] + boxes[:, 2:] // 2
    w, h = boxes[:, 2:].min(0) // 2

    def desc(x, y):
        crop = detail[:, y - h : y + h, x - w : x + w]
        return np.stack(
            [cv.resize(im, (8, 4), interpolation=cv.INTER_AREA) for im in crop]
        ).reshape(len(images), -1)

    first, second, mid = [desc(*p) for p in (*centers, centers.mean(0).astype(int))]
    x = np.concatenate([first[:n], second[:n], mid[:n], first[n:], second[n:]])
    labels = np.repeat(np.arange(3), n)
    pred = vote.classify(x, labels, seed)
    observed = pred[3 * n :].reshape(2, -1).T
    if (
        not np.array_equal(pred[: 3 * n], labels)
        or (observed[:m] != np.arange(2)).any()
    ):
        return None
    strength = np.stack(
        [detail[:, y : y + d, x : x + width].mean((1, 2)) for x, y, width, d in boxes],
        1,
    )
    cutoff = n + m
    missing = strength[cutoff:] < strength[:cutoff].min(0) * 0.5
    return observed[m:], missing


def ordinary_exterior(aligned, spread, n, m):
    """Keep earlier local warnings if the surrounding area is itself unusual."""
    outside = ~atlas.pad_mask(spread, 4)
    if not outside.any():
        return np.zeros(len(aligned) - n - m, bool)
    reference = np.median(aligned[:n:5].astype("f"), axis=0)
    peaks = np.array(
        [cv.blur(abs(im - reference).mean(2), (7, 7))[outside].max() for im in aligned]
    )
    return peaks[n + m :] <= peaks[: n + m].max()


def combine(previous, counts):
    base = previous[:, None]
    return np.concatenate([base, np.where(counts[:, :, :1] > 0, counts, base)], 1)


def compare(
    train, val, test, locations, conflict, seed, *, extent=False, envelope=False
):
    from . import site_chroma_profile, site_variant_envelope

    extent = extent or envelope

    policies = POLICIES + (site_chroma_profile.POLICIES[1:] if extent else ())
    if envelope:
        policies += site_variant_envelope.POLICIES[1:]
    empty = np.zeros((len(test), len(policies) - 1, *train.shape[1:3]), bool)
    if locations.shape[1] != 2:
        return empty
    labels = discovery.appearance_modes(train, seed)
    if not labels.max():
        return empty
    boxes = vote.common_boxes(locations, labels, train.shape[1:3])
    if boxes is None:
        return empty
    n, m = len(train), len(val)
    images = np.concatenate([train, val, test])
    centers = boxes[:, :2] + boxes[:, 2:] // 2
    transpose = np.ptp(centers, axis=0).argmax() == 0
    if transpose:
        images = images.transpose(0, 2, 1, 3)
        boxes = boxes[:, [1, 0, 3, 2]]
    aligned, shifts = register(images, n)
    scores = identify(aligned, boxes, n, m, seed)
    if scores is None:
        return empty
    observed, missing = scores
    swap = (observed == [1, 0]).all(1)
    selected = (missing & (observed == 2)) | swap[:, None]
    margin = round(np.median(boxes[:, 2]) / 8)
    y, x = np.indices(images.shape[1:3])
    regions = np.stack(
        [
            (x >= a - margin)
            & (x < a + w + margin)
            & (y >= b - margin)
            & (y < b + d + margin)
            for a, b, w, d in boxes
        ]
    )
    direct = (missing[:, :, None, None] & regions).any(1)
    learned = (selected[:, :, None, None] & regions).any(1)
    means = averages(aligned[:n], labels)
    variation = means.std(0).mean(2)
    spread = atlas.salient(np.sqrt(variation))
    variant = conflict[:, None, None] & spread
    combined = np.where(selected.any(1)[:, None, None], learned, variant)
    confirmed = learned | (variant & (observed == [0, 1]).all(1)[:, None, None])
    ordinary = ordinary_exterior(aligned, spread, n, m)
    guarded = np.where(
        selected.any(1)[:, None, None], learned, variant & ordinary[:, None, None]
    )
    masks = np.stack([direct, learned, variant, combined, confirmed, guarded], 1)
    if extent:
        masks = np.concatenate(
            [masks, site_chroma_profile.compare(aligned, spread, n, m, seed)], 1
        )
    if envelope:
        extra = site_variant_envelope.compare(
            aligned, means, boxes, spread, n + m, guarded, masks[:, -1]
        )
        masks = np.concatenate([masks, extra], 1)
    for i, dx in enumerate(shifts[n + m :]):
        masks[i] = translate(masks[i].transpose(1, 2, 0), dx).transpose(2, 0, 1)
    return masks.transpose(0, 1, 3, 2) if transpose else masks
