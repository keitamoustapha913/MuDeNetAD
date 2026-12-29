"""Estimate missing and surplus material relative to a learned mobile component."""

import cv2 as cv
import numpy as np
from scipy.ndimage import distance_transform_edt


def quantize(im, step):
    b, g, r = (im.astype("i") // step).transpose(2, 0, 1)
    levels = 256 // step
    return (b * levels + g) * levels + r


def components(mask):
    return cv.connectedComponentsWithStats(mask.astype("B"))[1:]


def align(im, mask, typical, radius):
    """Align the major axes, pointing the brighter context toward the right."""
    labels, stats, centers = components(mask)
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    near = np.abs(y) < radius * 0.06
    for i in np.flatnonzero(abs(stats[:, 4] / typical - 1) < 0.1):
        xy = np.column_stack(np.where(labels == i)[::-1])
        axis = np.linalg.eigh(np.cov(xy.T))[1][:, -1]
        grid = (
            np.stack([x * axis[0] - y * axis[1], x * axis[1] + y * axis[0]], 2)
            + centers[i]
        )
        grid = grid.astype("f")
        patch = cv.remap(im, grid, None, cv.INTER_LINEAR)
        obj = cv.remap(np.float32(labels == i), grid, None, cv.INTER_LINEAR)
        ends = near & (abs(x) > 0.42 * radius) & (abs(x) < 0.85 * radius)
        if patch[ends & (x < 0)].mean() > patch[ends & (x > 0)].mean():
            patch = patch[::-1, ::-1]
            obj = obj[::-1, ::-1]
        yield patch, obj


def templates(train, table, typical):
    radius = round(2.7 * np.sqrt(typical))
    aligned = [
        pair
        for im in train[::20]
        for pair in align(im, table[quantize(im, 32)] > 0.5, typical, radius)
    ]
    if len(aligned) < 10:
        return []
    patches, objects = zip(*aligned, strict=True)
    body = np.mean(objects, 0).astype("f")
    scene = np.median(patches, 0)
    channel = scene[body > 0.5].mean(0).argmax()
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    flank = (x > 0.35 * radius) & (x < 0.85 * radius) & (abs(y) < 0.04 * radius)
    context = np.where(
        flank, np.clip((scene[:, :, channel] - 40) / 40, 0, 1), 0
    ).astype("f")
    offset = round(radius * 0.09)
    context = (
        context - 0.5 * np.roll(context, offset, 0) - 0.5 * np.roll(context, -offset, 0)
    )
    bank = []
    for angle in range(0, 360, 5):
        mat = cv.getRotationMatrix2D((radius, radius), angle, 1)
        bank.append(tuple(cv.warpAffine(v, mat, body.shape) for v in (body, context)))
    return channel, bank


def match(im, mask, labels, ids, center, model, extra):
    channel, bank = model
    half = len(bank[0][0]) // 2
    radius = half + round(half * (0.6 if extra else 0.36))
    cx, cy = np.rint(center).astype(int)

    def crop(z):
        return cv.copyMakeBorder(z, radius, radius, radius, radius, cv.BORDER_CONSTANT)[
            cy : cy + 2 * radius + 1, cx : cx + 2 * radius + 1
        ]

    obj = crop(np.isin(labels, ids).astype("f"))
    bright = crop(
        np.clip(
            (
                cv.morphologyEx(
                    im[:, :, channel], cv.MORPH_TOPHAT, np.ones((5, 5), "B")
                ).astype("f")
                - 25
            )
            / 75,
            0,
            1,
        )
        * (1 - mask)
    )
    best = -np.inf
    for body, context in bank:
        score = cv.matchTemplate(obj, body, cv.TM_CCORR) + 1.5 * cv.matchTemplate(
            bright, context, cv.TM_CCORR
        )
        _, s, _, (x, y) = cv.minMaxLoc(score)
        if s > best:
            best = s
            win = (x, y, body)
    x, y, body = win
    expected = np.zeros_like(obj)
    expected[y : y + len(body), x : x + len(body)] = body
    difference = (
        (obj > 0) & (expected < 0.15) if extra else (expected > 0.24) & (obj == 0)
    )
    kernel = np.ones((3, 3), "B")
    diff = cv.morphologyEx(np.uint8(difference), cv.MORPH_OPEN, kernel)
    result = np.zeros((im.shape[0] + 2 * radius, im.shape[1] + 2 * radius), "B")
    result[cy : cy + len(diff), cx : cx + len(diff)] = cv.dilate(diff, kernel)
    return result[radius:-radius, radius:-radius] > 0


def fill(mask):
    labels, stats, _ = components(mask)
    if len(stats) < 2:
        return 0
    idx = 1 + stats[1:, 4].argmax()
    points = np.column_stack(np.where(labels == idx)[::-1]).astype("f")
    return stats[idx, 4] / np.prod(np.array(cv.minAreaRect(points)[1]) + 1)


def shape_change(im, mask, boxes, typical, model, direction_net=None):
    labels, stats, centers = components(mask)
    closed = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((5, 5), "B"))
    _, sizes, points = components(closed)
    missing = np.flatnonzero(
        (sizes[:, 4] > 0.35 * typical) & (sizes[:, 4] < 0.8 * typical)
    )
    amounts = np.array([mask[y : y + h, x : x + w].sum() for x, y, w, h in boxes])
    if (
        len(missing) == 1
        and amounts.min() > 0.3 * typical
        and amounts.max() < 1.5 * typical
    ):
        center = points[missing[0]]
        idx = 1 + np.linalg.norm(centers[1:] - center, axis=1).argmin()
        if direction_net is not None:
            from . import site_cell_direction

            oriented = site_cell_direction.complete(
                direction_net, im, mask, labels, idx, center, model
            )
            if oriented is not None:
                return oriented
        return match(im, mask, labels, [idx], center, model, False)
    if (amounts > 1.5 * typical).sum() == 1 and amounts.min() > 0.6 * typical:
        x, y, w, h = boxes[amounts.argmax()]
        a, b = centers.T
        ids = np.flatnonzero(
            (a >= x)
            & (a < x + w)
            & (b >= y)
            & (b < y + h)
            & (stats[:, 4] > 0.28 * typical)
            & (stats[:, 4] < 3 * typical)
        )
        if len(ids):
            extra = match(im, mask, labels, ids, centers[ids].mean(0), model, True)
            if fill(extra) > 0.8:
                return extra
    return None


def evidence(im, mask, background, inside, core, distance):
    rare = (distance[quantize(im, 8)] > 2.5) & inside
    occupied = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((4, 4), "B"))
    occupied = cv.dilate(occupied, np.ones((7, 7), "B"))
    delta = cv.subtract(im, background)
    diff = cv.max(delta[:, :, 0], cv.max(delta[:, :, 1], delta[:, :, 2]))
    free = np.uint8((diff > 9) & (occupied == 0) & core)
    free = cv.morphologyEx(free, cv.MORPH_OPEN, np.ones((5, 5), "B"))
    for field in (rare, free):
        labels, stats, _ = components(field)
        idx = 1 + stats[1:, 4].argmax() if len(stats) > 1 else 0
        yield (stats[idx, 4] if idx else 0, labels == idx)


def refine(train, inside, table):
    """Correct foreground colors using their frequency inside discovered cells."""
    total = np.zeros(512)
    positive = np.zeros_like(total)
    for im in train[::4]:
        codes = quantize(im, 32)
        total += np.bincount(codes.ravel(), minlength=512)
        positive += np.bincount(codes[inside], minlength=512)
    fraction = positive / (total + 10)
    colors = np.indices((8, 8, 8)).reshape(3, -1)
    weights = positive * table
    if not weights.sum():
        return table
    center = colors @ weights / weights.sum()
    hi, lo = center.argmax(), center.argmin()
    similar = colors[hi] - colors[lo] >= 0.65 * (center[hi] - center[lo])
    return ((table > 0.5) & (fraction > 0.3)) | ((fraction > 0.95) & similar)


def review(
    images,
    cells,
    table,
    typical,
    *,
    extension_seed=None,
    reconstruction=False,
    identity=False,
    direction=False,
    centerline=False,
):
    train, val, test = images
    height, width = train.shape[1:3]
    full = np.stack(
        [
            cv.resize(m.astype("B"), (width, height), interpolation=cv.INTER_NEAREST)
            for m in cells
        ]
    )
    inside = full.any(0)
    core = cv.erode(np.uint8(inside), np.ones((17, 17), "B")) > 0
    boxes = [cv.boundingRect(m) for m in full]
    background = np.median(train[::10], 0).astype("B")
    counts = np.sum(
        [np.bincount(quantize(im, 8)[inside], minlength=32768) for im in train[::4]], 0
    )
    distance = distance_transform_edt((counts < 15).reshape(32, 32, 32)).ravel()
    if typical < 50 or typical > inside.sum() / len(cells) * 0.25:
        return {}
    table = refine(train, inside, table)
    model = templates(train, table, typical)
    if not model:
        return {}
    args = background, inside, core, distance

    def foreground(im):
        return np.uint8(table[quantize(im, 32)] > 0.5)

    limits = np.max(
        [[size for size, _ in evidence(im, foreground(im), *args)] for im in val], 0
    )
    changes = {}
    color_alarms = set()
    direction_net = None
    if direction and extension_seed is not None:
        from . import site_cell_direction

        direction_net = site_cell_direction.train_review(
            train, table, typical, model, extension_seed
        )
    recognizer = None
    if identity and extension_seed is not None:
        from . import site_cell_identity

        recognizer = site_cell_identity.train_review(
            train, val, table, typical, model, extension_seed
        )

    for i, im in enumerate(test):
        mask = foreground(im)
        (spots, stain), (area, foreign) = evidence(im, mask, *args)
        if (
            area > 2 * limits[1]
            and np.median(np.max(im[foreign], 1) - np.min(im[foreign], 1)) > 10
        ):
            out = cv.dilate(foreign.astype("B"), np.ones((3, 3), "B")) > 0
            if recognizer is not None:
                out = site_cell_identity.complete(
                    im, out, mask, background, model, recognizer
                )
            color_alarms.add(i)
        elif spots > limits[0]:
            out = cv.dilate(np.uint8(stain), np.ones((3, 3), "B")) > 0
            color_alarms.add(i)
        else:
            out = shape_change(im, mask, boxes, typical, model, direction_net)
        if out is not None and out.any():
            changes[i] = out
    if extension_seed is not None:
        from . import site_cell_extensions

        changes.update(
            site_cell_extensions.review(
                images, table, typical, extension_seed, changes, centerline=centerline
            )
        )
    if reconstruction:
        from . import site_cell_reconstruction

        changes.update(
            site_cell_reconstruction.review(
                images, table, typical, model, full, color_alarms
            )
        )
    return changes
