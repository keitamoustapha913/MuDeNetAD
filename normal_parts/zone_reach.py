"""Look for missing material along the axis selected by the direction network."""

import cv2 as cv
import numpy as np
import torch

from .zone_direction import crops, orient


def weakest(direction, image):
    model = direction.extension.contrast
    items = list(crops(model, image, minimum=0.6))
    if not items:
        return None
    signs = orient(direction.sign, [t for t, _ in items])
    hi, lo, span = model.channels
    best = None
    for (tile, mat), sign in zip(items, signs, strict=True):
        if abs(sign) < np.log(19):
            continue
        if sign < 0:
            mat[:, 2] -= [40, 40]
            mat *= -1
            mat[:, 2] += [40, 40]
            tile = cv.warpAffine(image, mat, (112, 80))
        # Look for a sustained gap rather than a single low-contrast pixel.
        strip = tile[32:49, 64:92]
        contrast = strip[:, :, hi].astype("f") - strip[:, :, lo]
        low = np.convolve(contrast.max(0), np.ones(10) / 10, "valid").min()
        width = np.median((contrast > 0.1 * span).sum(0))
        if best is None or low < best[0]:
            best = (float(low), width, mat)
    return best


def outline(logits, mat, shape, width):
    # Broader responses can include both an observed bend and a missing tip.
    rows = np.nonzero(logits > 0)[0]
    if not len(rows):
        return None
    bent = 2 * np.ptp(np.percentile(rows, [10, 90])) > 3 * width
    field = cv.warpAffine(
        cv.resize(logits, (80, 64)),
        cv.invertAffineTransform(mat),
        shape[::-1],
        borderValue=-12,
    )
    if bent:
        mask = (
            cv.dilate(
                np.uint8(field > 0), cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))
            )
            > 0
        )
    else:
        mask = field > np.log(3)
    return mask if mask.any() else None


class ZoneReach:
    @classmethod
    def learn(cls, direction, validation):
        if direction is None:
            return None
        stats = [
            row for im in validation if (row := weakest(direction, im)) is not None
        ]
        if not stats:
            return None
        self = cls()
        self.direction = direction
        self.minimum = min(r[0] for r in stats) * 0.5
        self.width = float(np.median([r[1] for r in stats]))
        return self if self.minimum > 0 and self.width > 0 else None

    @torch.no_grad()
    def predict(self, image):
        row = weakest(self.direction, image)
        if row is None or row[0] >= self.minimum:
            return None
        mat = row[2].copy()
        mat[:, 2] -= [30, 8]
        tile = cv.warpAffine(image, mat, (80, 64))
        batch = torch.from_numpy(np.stack([tile, tile[::-1]]))
        a, b = self.direction.extension.net(batch).numpy()
        return outline((a + b[::-1]) / 2, mat, image.shape[:2], self.width)
