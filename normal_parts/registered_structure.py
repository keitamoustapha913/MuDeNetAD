"""Look for erased background structure in registered repeated inventories."""

import cv2 as cv
import numpy as np

from .role_mass import shift
from .stationary import gray, register


def predict(model, frame, image):
    offset = frame.estimate(image)
    reference = model.ref
    transform = np.float32([[1, 0, -offset[0]], [0, 1, -offset[1]]])
    # Fill the unseen part with the normal reference so cropping does not
    # create a dark region that looks like an erasure.
    aligned = cv.warpAffine(
        gray(image),
        transform,
        reference.shape[::-1],
        dst=reference.copy(),
        flags=cv.INTER_NEAREST,
        borderMode=cv.BORDER_TRANSPARENT,
    )
    score, mask = model.response(aligned, register(aligned, reference))
    if score <= model.limit:
        return None
    visible = shift(np.uint8(mask), offset) > 0
    return visible if visible.any() else None
