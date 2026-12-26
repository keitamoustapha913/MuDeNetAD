"""Generate candidate completions from level sets and closed edges."""

import cv2 as cv
import numpy as np


def crop(prior):
    x, y, w, h = cv.boundingRect(np.uint8(prior))
    if not w or w * h > prior.size * 0.2:
        return None
    d = int(max(w, h) * 0.8) + 8
    return np.s_[max(y - d, 0) : y + h + d, max(x - d, 0) : x + w + d]


def layers(gray):
    for sigma in (0.8, 2):
        blurred = cv.GaussianBlur(gray, (0, 0), sigma)
        for level in np.unique(np.percentile(blurred, np.arange(10, 100, 5))):
            mask = np.uint8(blurred > level)
            yield mask
            yield 1 - mask
        for threshold in (6, 15, 32, 64):
            edges = cv.Canny(blurred, threshold, threshold * 2, L2gradient=True)
            for w in (1, 3, 7):
                yield cv.morphologyEx(edges, cv.MORPH_CLOSE, np.ones((w, w), np.uint8))


def pool(image, prior):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    area = int(prior.sum())
    seen = set()
    for layer in layers(gray):
        for contour in cv.findContours(layer, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
            if not area * 0.2 < cv.contourArea(contour) < area * 4:
                continue
            x, y, w, h = cv.boundingRect(contour)
            if not x * y or x + w >= gray.shape[1] or y + h >= gray.shape[0]:
                continue
            mask = cv.drawContours(np.zeros_like(gray), [contour], 0, 1, -1) > 0
            shared = int((prior & mask).sum())
            if 5 * shared < area + mask.sum() - shared:
                continue
            key = np.packbits(mask).tobytes()
            if key not in seen:
                seen.add(key)
                yield mask


def diagnostic(dataset, cache):
    """Use annotations only to estimate the headroom of the contour pool."""
    import json
    from pathlib import Path

    from .edge_progress import comparison
    from .substance_results import summarize
    from .warning_cache import score, verified_masks

    inventory = json.loads(
        Path("normal_parts_shared_composition_results.json").read_text()
    )
    for s, rows in comparison(Path("."))[0].items():
        out = rows.copy()
        for k, im, m, t in verified_masks(dataset, cache, s, {"images": rows}):
            r = crop(m)
            if r is None or inventory[s]["screw_bag"]["images"][k][2]:
                continue
            options = [score(candidate, t[r]) for candidate in pool(im[r], m[r])]
            best = min([rows[k]] + options, key=lambda x: x[2] - 2 * x[1])
            out[k] = [rows[k][0], *best[1:]]
        print(s, summarize(out))


if __name__ == "__main__":
    import sys
    from pathlib import Path

    cv.setNumThreads(1)
    diagnostic(Path(sys.argv[1]), Path(sys.argv[2]))
