"""Cross-check a region-wide material alarm with the detected individual contents."""

import numpy as np

from .patch_origin import appearances
from .shared_composition import vacancy_mask


def inspect(model, image, mask):
    inventory = model.inventory
    region = inventory.region
    if not mask[region].all():
        return None
    row = np.column_stack(model.detector.locate(image))
    count = int((row[:, 2] >= inventory.vacancy.threshold).sum())
    labels, margin = inventory.net.identify(
        appearances(image, row, inventory.radius)[None]
    )
    expected = inventory.net.expected
    same = np.array_equal(np.bincount(labels[0], minlength=len(expected)), expected)
    complete = count == len(row) - 1 and same
    missing = vacancy_mask(model, image) if count == len(row) - 2 else None
    return complete, float(margin[0]), count, mask & ~region, missing


def decision(complete, confidence, limit, residual, vacancy, *, mode="supported"):
    """Keep ambiguous alarms unless a smaller marked area has independent support."""
    if mode not in ("supported", "vacancy", "clear", "before"):
        raise ValueError("Unknown inventory policy")
    if mode == "before" or confidence < limit:
        return "prior"
    if vacancy:
        return "vacancy"
    if complete and (mode == "clear" or (mode == "supported" and residual)):
        return "residual"
    return "prior"


def refine(model, image, mask):
    event = inspect(model, image, mask)
    if event is None:
        return mask
    complete, confidence, _, residual, missing = event
    choice = decision(
        complete,
        confidence,
        model.inventory.net.limit,
        residual.any(),
        missing is not None,
    )
    if choice == "vacancy":
        return residual | missing
    return residual if choice == "residual" else mask


def guarded_fallback(joint, image):
    """Refine material alarms before using the shared surface fallback."""
    model = joint.composition.model
    mask = model.predict(image, np.zeros(image.shape[:2], bool))
    if mask.any():
        return refine(model, image, mask)
    missing = vacancy_mask(model, image)
    if missing is not None and missing.any():
        return missing
    return joint.surface.masks(image)["global"]
