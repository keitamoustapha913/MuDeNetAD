"""Snap uncertain warning boundaries to nearby image edges using geodesic distance."""

import cv2 as cv
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def snap(image, mask, width):
    x, y, w, h = cv.boundingRect(np.uint8(mask))
    if not w or w * h > mask.size * 0.2:
        return mask
    d = width + 3
    box = np.s_[max(0, y - d) : y + h + d, max(0, x - d) : x + w + d]
    tile = mask[box]
    dist = distance_transform_edt(tile) - distance_transform_edt(~tile)
    if dist.max() <= width or dist.min() >= -width:
        return mask
    gray = cv.cvtColor(image[box], cv.COLOR_BGR2GRAY).astype("f")
    edge = cv.magnitude(cv.Sobel(gray, -1, 1, 0), cv.Sobel(gray, -1, 0, 1))
    cost = 1 + (edge / max(np.median(edge), 1)) ** 2
    ids = np.arange(tile.size).reshape(tile.shape)
    rows, cols, weights = [], [], []
    for left, right, length in (
        (ids[:-1], ids[1:], 1),
        (ids[:, :-1], ids[:, 1:], 1),
        (ids[:-1, :-1], ids[1:, 1:], np.sqrt(2)),
        (ids[1:, :-1], ids[:-1, 1:], np.sqrt(2)),
    ):
        keep = (abs(dist.ravel()[left]) <= width + 1) & (
            abs(dist.ravel()[right]) <= width + 1
        )
        a, b = left[keep], right[keep]
        rows.append(a)
        cols.append(b)
        weights.append((cost.ravel()[a] + cost.ravel()[b]) * length)
    graph = csr_matrix(
        (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
        shape=(tile.size, tile.size),
    )

    def travel(signed):
        start = np.flatnonzero((signed > width) & (signed <= width + 1))
        return dijkstra(graph, directed=False, indices=start, min_only=True).reshape(
            tile.shape
        )

    a, b = travel(dist), travel(-dist)
    changed = mask.copy()
    band = (abs(dist) <= width) & (a != b)
    changed[box][band] = (a < b)[band]
    return changed


def votes(image, mask, width):
    """Compare local appearance at each pixel with both sides of the warning."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    color = image.astype("f")
    detail = abs(gray - cv.blur(gray, (5, 5)))
    planes = np.dstack(
        (
            gray,
            2 * detail,
            2 * (color[:, :, 0] - color[:, :, 1]),
            2 * (color[:, :, 2] - color[:, :, 1]),
        )
    )

    def avg(a):
        return cv.boxFilter(a, -1, (width * 4 + 1,) * 2)

    def distance(side):
        weights = avg(np.float32(side))[..., None]
        center = avg(planes * side[..., None]) / weights.clip(1e-5)
        return np.linalg.norm(planes - center, axis=2)

    inside = distance(cv.erode(np.uint8(mask), np.ones((3, 3), np.uint8)) > 0)
    outside = distance(cv.erode(np.uint8(~mask), np.ones((3, 3), np.uint8)) > 0)
    return (outside - inside) / (outside + inside + 1)
