"""Align recurring detail and its surrounding print independently."""

import cv2 as cv
import numpy as np

from .discovery import appearance_modes
from .site_focus import select
from .site_hide import describe, detail, split


def ready(im):
    return cv.resize(im, (288, 288), interpolation=cv.INTER_AREA)


def texture(images, center):
    y, x = np.array(center) * 2
    out = []
    for im in images:
        g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
        a = g - cv.GaussianBlur(g, (0, 0), 2)
        out.append(
            cv.copyMakeBorder(a, 92, 92, 92, 92, cv.BORDER_REFLECT)[
                y : y + 184, x : x + 184
            ]
        )
    return np.stack(out)


def match(im, t, mask=None):
    if mask is None:
        z = cv.matchTemplate(im, t, cv.TM_CCORR_NORMED)
    else:
        z = cv.matchTemplate(im, t, cv.TM_CCORR_NORMED, mask=mask.astype("uint8"))
    y, x = np.unravel_index(
        np.nan_to_num(z, nan=-1.0, posinf=-1.0, neginf=-1.0).argmax(), z.shape
    )
    return int(y), int(x), float(np.clip(np.nan_to_num(z[y, x]), -1, 1))


def prototype(batch):
    # Start with a central example, then align all samples to a common frame.
    ref = batch[np.square(batch - batch.mean(0)).mean((1, 2)).argmin(), 20:92, 20:92]
    for _ in range(2):
        aligned = []
        for im in batch:
            y, x, _ = match(im, ref)
            aligned.append(im[y : y + 72, x : x + 72])
        ref = np.median(aligned, 0).astype("f")
    pos = np.array([match(im, ref)[:2] for im in batch])
    pos += 20 - np.rint(np.median(pos, 0)).astype(int)
    return np.median(
        [
            im[y : y + 72, x : x + 72]
            for im, (y, x) in zip(batch, pos, strict=True)
            if min(y, x) >= 0 and max(y, x) <= 40
        ],
        0,
    ).astype("f")


def component(t):
    energy = cv.blur(np.abs(t), (7, 7))
    n, labels, stats, centers = cv.connectedComponentsWithStats(
        (energy > 0.35 * energy.max()).astype("uint8")
    )
    if n < 2:
        return None
    size = stats[1:, cv.CC_STAT_AREA]
    j = 1 + np.argmax(size / (1 + np.square(centers[1:] - 36).sum(1) / 256))
    mask = labels == j
    return cv.morphologyEx(
        mask.astype("uint8"), cv.MORPH_CLOSE, np.ones((7, 7), "uint8")
    ).astype(bool)


def train_bank(train, small):
    labels = appearance_modes(small)
    if len(np.unique(labels)) < 2:
        return None
    means, _, strong, hidden = split(small, labels)
    chosen = select(detail(small, hidden), labels)
    if chosen is None or chosen[0] < 0.9 * len(train):
        return None
    center = chosen[1]
    batch = texture(train, center)
    bank = []
    for j in np.unique(labels):
        group = batch[labels == j]
        t = prototype(group[:, 36:-36, 36:-36])
        mask = component(t)
        if mask is None or mask.mean() > 0.5:
            return None
        aligned = []
        for im in group:
            y, x, _ = match(im[36:-36, 36:-36], t, mask)
            aligned.append(im[y + 12 : y + 132, x + 12 : x + 132])
        ref = np.median(aligned, 0).astype("f")
        mask = np.pad(mask, 24)
        context = cv.dilate(mask.astype("uint8"), np.ones((17, 17), "uint8")) == 0
        bank.append((ref, mask, context))
    return center, means, strong, bank


def predict(model, photos, small):
    center, means, strong, bank = model
    groups = np.stack(
        [np.square(small[:, strong] - m[strong]).mean((1, 2)) for m in means], 1
    ).argmin(1)
    scores = []
    masks = []
    for im, j in zip(texture(photos, center), groups, strict=True):
        matches = [match(im, t, mask) for t, mask, _ in bank]
        k = int(np.argmax([m[2] for m in matches]))
        t, _, context = bank[k]
        y, x, around = match(im, t, context)
        v, u, inside = matches[k]
        scores.append([around, inside, np.hypot(y - v, x - u), j, k])
        masks.append(((y, x), (v, u)))
    return np.asarray(scores), masks


def render(model, score, positions, cut, mode):
    center, _, _, bank = model
    _, inside, _, j, k = score
    missing = inside < cut
    mask = bank[int(j if missing else k)][1].astype("uint8")
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    if mode != "raw":
        cv.fillConvexPoly(mask, cv.convexHull(np.vstack(contours)), 1)
    result = np.zeros((288, 288), "f")
    for pos in positions[: 1 if missing or mode == "expected" else 2]:
        y, x = np.array(center) * 2 - 92 + pos
        r, c = np.nonzero(mask)
        result[(r + y).clip(0, 287), (c + x).clip(0, 287)] = 1
    return result


def alarms(scores, n, factor=2.0):
    if n < 2 or n >= len(scores) or not np.isfinite(scores).all():
        raise ValueError("Invalid reference or query scores")
    ref = scores[:n]
    around, inside, shift, j, k = scores[n:].T
    reliable = (ref[:, 3] == ref[:, 4]).all()
    return (
        reliable
        & (around >= ref[:, 0].min())
        & (shift > factor * ref[:, 2].max())
        & ((j == k) | (inside < ref[:, 1].min()))
    )


def decisions(scores, n, occupied, factor=2.0, quantile=0.05):
    flags = alarms(scores, n, factor)
    return flags & (
        ~np.asarray(occupied, bool)
        | (scores[n:, 0] >= np.quantile(scores[:n, 0], quantile))
    )


def inspect(train, validation, photos, prior):
    train = np.stack([ready(im) for im in train])
    model = train_bank(train, np.stack([describe(im) for im in train]))
    if model is None:
        return list(prior)
    query = np.stack([ready(im) for batch in (validation, photos) for im in batch])
    scores, positions = predict(model, query, np.stack([describe(im) for im in query]))
    n = len(validation)
    selected = decisions(scores, n, [m.any() for m in prior])
    results = []
    for i, (old, flag) in enumerate(zip(prior, selected, strict=True), n):
        if not flag:
            results.append(old)
            continue
        field = render(
            model, scores[i], positions[i], scores[:n, 1].min() * 0.75, "union"
        )
        results.append(cv.resize(field, old.shape[::-1]) > 0.5)
    return results
