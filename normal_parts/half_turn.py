"""Look for a second half of a partial warning using local rotation agreement."""

import cv2 as cv
import numpy as np


def evidence(im):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    grad = cv.magnitude(
        cv.Sobel(gray, cv.CV_32F, 1, 0), cv.Sobel(gray, cv.CV_32F, 0, 1)
    )
    return cv.GaussianBlur(np.sqrt(grad), (5, 5), 1)


def candidate(field, mask):
    x, y, w, h = cv.boundingRect(np.uint8(mask))
    size = round(np.sqrt(mask.sum()))
    if size < 6 or max(w, h) > 3 * size:
        return None
    d = size * 2
    a, b = max(0, x - d), max(0, y - d)
    local = field[b : y + h + d, a : x + w + d]
    window = np.s_[y : y + h, x : x + w]
    part = mask[window][::-1, ::-1].copy()
    template = field[window][::-1, ::-1].copy()
    scores = cv.matchTemplate(local, template, cv.TM_CCOEFF_NORMED, mask=np.uint8(part))
    overlap = cv.matchTemplate(
        mask[b : y + h + d, a : x + w + d].astype("f"), part.astype("f"), cv.TM_CCORR
    )
    scores[(overlap > 0.02 * mask.sum()) | ~np.isfinite(scores)] = -1
    _, value, _, (u, v) = cv.minMaxLoc(scores)
    if value <= 0:
        return None
    other = np.zeros_like(mask)
    other[b + v : b + v + h, a + u : a + u + w] = part
    return value, other


def inspect(root, cache):
    from pathlib import Path

    from .anchor_progress import compare
    from .warning_cache import verified_masks

    for s, record in compare(Path("."))[0].items():
        for key, image, mask, truth in verified_masks(root, cache, s, record):
            if mask.any():
                result = candidate(evidence(image), mask)
                if result:
                    value, region = result
                    yield s, key, value, int((region & truth & ~mask).sum())


if __name__ == "__main__":
    import sys
    from pathlib import Path

    for row in inspect(*map(Path, sys.argv[1:])):
        print(*row)
