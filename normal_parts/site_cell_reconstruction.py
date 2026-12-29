"""Re-anchor a learned silhouette on a surviving end when the centroid shifts."""

import cv2 as cv
import numpy as np

from .site_cell_surfaces import components, quantize


def profile(body):
    """Require two distinct broad ends separated by a narrow middle."""
    radius = len(body) // 2
    widths = body.sum(0)
    peaks = np.array([widths[:radius].argmax(), radius + widths[radius:].argmax()])
    spacing = int(np.diff(peaks)[0])
    if spacing < 6 or widths[peaks].min() <= 1.5 * widths[radius]:
        return None
    return peaks, widths[peaks], spacing


def candidates(mask, typical, model):
    _, widths, spacing = model
    span = round(0.7 * spacing)
    inner = round(0.2 * spacing)
    half = round(spacing / 2)
    y, x = np.mgrid[-half : half + 1, -span : span + 1]
    labels, stats, centers = components(mask)
    for i in 1 + np.flatnonzero(abs(stats[1:, 4] / typical - 0.8) < 0.4):
        left, top, w, h, area = stats[i]
        region = labels[top : top + h, left : left + w] == i
        xy = np.column_stack(np.where(region)[::-1])
        axis = np.linalg.eigh(np.cov(xy.T))[1][:, -1]
        grid = centers[i] + x[:, :, None] * axis + y[:, :, None] * [-axis[1], axis[0]]
        aligned = cv.remap(mask, grid.astype("f"), None, cv.INTER_NEAREST)
        trace = cv.blur(aligned.sum(0).astype("f")[None], (3, 1))[0]
        ends = np.stack([trace[: span - inner + 1][::-1], trace[span + inner :]])
        weak, strong = np.argsort(ends.max(1))
        if (
            ends[weak].max() >= 0.7 * widths.min()
            or ends[strong].max() < 0.8 * widths.min()
        ):
            continue
        offset = inner + int(ends[strong].argmax())
        direction = axis if strong else -axis
        yield (
            offset,
            centers[i] + offset * direction,
            direction,
            ends[strong].max(),
            area,
        )


def restore(shape, body, context, model, candidate, typical):
    peaks, widths, spacing = model
    _, anchor, direction, width, area = candidate
    # The smaller surviving end predicts a missing larger end and its extension.
    surviving = int(
        np.argmin(widths)
        if width < widths.mean() * 1.04 and area < 0.8 * typical
        else np.argmax(widths)
    )
    sign = 2 * surviving - 1
    radius = len(body) // 2
    expected = (body > 0.2) & (sign * (np.arange(len(body)) - radius) < -0.2 * spacing)
    expected |= (context > 0.45) & (sign * (np.arange(len(body)) - radius) < 0)
    axis = direction * sign
    rotation = np.array([axis, [-axis[1], axis[0]]]).T
    transform = np.column_stack(
        [rotation, anchor - rotation @ [peaks[surviving], radius]]
    )
    projected = cv.warpAffine(
        expected.astype("B"), transform, shape[::-1], flags=cv.INTER_NEAREST
    )
    return cv.dilate(projected, np.ones((3, 3), "B")) > 0


def review(images, table, typical, templates, cells, protected=()):
    _, val, test = images
    body, context = templates[1][0]
    model = profile(body)
    if model is None or not len(val):
        return {}

    def observe(im):
        return candidates(np.uint8(table[quantize(im, 32)] > 0.5), typical, model)

    # Dividers can hide one end without shifting the visible peak far inward.
    limit = min([0.38 * model[2], *(c[0] - 1 for im in val for c in observe(im))])
    changes = {}
    for i, im in enumerate(test):
        if i in protected:
            continue
        matches = [c for c in observe(im) if c[0] < limit]
        if len(matches) == 1:
            predicted = restore(im.shape[:2], body, context, model, matches[0], typical)
            x, y = np.rint(matches[0][1]).astype(int)
            if not (0 <= x < im.shape[1] and 0 <= y < im.shape[0]):
                continue
            # A continuation entirely beyond the learned cell is ambiguous.
            home = cells[cells[:, y, x] > 0]
            if not len(home) or not predicted.any():
                continue
            if home[:, predicted].mean() < 0.1:
                continue
            changes[i] = predicted
    return changes
