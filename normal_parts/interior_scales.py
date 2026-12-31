"""Estimate interior depth on healthy images and inspect multiple texture scales."""

import cv2 as cv
import numpy as np
import torch

from . import interior_flow as flow

WIDTHS = (11, 3, 7)


def margin(images, mask):
    levels = []
    for image in images:
        distance = flow.depth(image)
        positive = distance[mask & (distance > 0)]
        if positive.size:
            levels.append(
                cv.threshold(positive.clip(max=255).astype("B"), 0, 1, cv.THRESH_OTSU)[
                    0
                ]
            )
    return float(np.median(levels)) if levels else None


def pool(scores, selected):
    return np.stack([[cv.blur(f * selected, (w, w)) for f in scores] for w in WIDTHS])


def choose(joint, mode):
    broad, fine, medium = joint
    if broad.max() > 1:
        return broad
    if mode == "broad" or fine.max() <= 1:
        return None
    if mode == "fine":
        return fine
    # Keep a wider outline only if it includes the triggering peak.
    peak = np.unravel_index(fine.argmax(), fine.shape)
    if medium.max() > 0 and medium[peak] >= 0.3 * medium.max():
        _, labels = cv.connectedComponents(np.uint8(medium >= 0.3 * medium.max()))
        if labels[peak] == labels.flat[medium.argmax()]:
            return medium
    return fine


def fit_images(train, valid, *, learned=False):
    result = fit_shared(train, valid, learned=learned)
    return None if result is None else result[0]


def fit_shared(train, valid, *, learned):
    """Expose the fitted gates for reuse by a second appearance model."""
    if len(train) < 5 or not len(valid):
        return None
    fitted = flow.fit_density(train)
    if fitted is None:
        return None
    mask, models = fitted
    crop = flow.region(mask)
    part = mask[crop]
    limit = margin((im[crop] for im in train), part)
    if limit is None or limit <= 0:
        return None
    if learned:
        from . import interior_depth

        gates = [
            interior_depth.fit(train, valid, mask, limit, augment=augment)
            for augment in (True, False)
        ]
        checks = [
            check
            for gate in gates
            if (check := detector(valid, mask, models, gate)) is not None
        ]
        return (cascade(checks) if checks else None), (mask, gates)
    return detector(valid, mask, models, reference_gate(part, limit)), None


def cascade(checks):
    def predict(image, prior):
        for check in checks:
            if prior.any():
                break
            prior = check(image, prior)
        return prior

    return predict


def reference_gate(part, limit):
    border = flow.border_distance(part)[::3, ::3]
    return lambda im: (border > limit) & (flow.depth(im)[::3, ::3] > limit)


def detector(valid, mask, models, gate, *, features=flow.features, width=None):
    crop = flow.region(mask)
    part = mask[crop]
    inside = part[::3, ::3]

    @torch.no_grad()
    def fields(image):
        im = image[crop]
        selected = inside & gate(im)
        scores = np.zeros((len(models), *inside.shape), "f")
        if selected.any():
            values = torch.from_numpy(features(im)[selected])
            for layer, (net, mu, sd) in zip(scores, models, strict=True):
                layer[selected] = net((values - mu) / sd).numpy()
        if width is not None:
            return np.stack([cv.blur(f, (width, width)) for f in scores])[None]
        return pool(scores, selected)

    limits = np.max([fields(im).max((2, 3)) for im in valid], axis=0)
    if not np.isfinite(limits).all() or limits.min() <= 0:
        return None

    def predict(image, prior, *, mode="joint"):
        if prior.any():
            return prior
        joint = (fields(image) / limits[:, :, None, None]).min(1)
        if width is None:
            score = choose(joint, mode)
        else:
            score = joint[0] if joint[0].max() > 1 else None
        if score is None:
            return prior
        out = prior.copy()
        out[crop] = list(flow.outlines(score, part))[-1]
        return out

    return predict
