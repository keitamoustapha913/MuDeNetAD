"""Look for disrupted repetitions on assigned parts and dim repetitions elsewhere."""

import cv2 as cv
import numpy as np

from . import extent_sets, site_dim_mask, site_dim_span
from .site_pitch import Pitch
from .site_wave import WaveReview

METHODS = (
    "geometric",
    *Pitch.names,
    "wave",
    "conditional",
    "combined_surface",
    "unrestricted",
    "completed",
)


def complete(image, mask, segmenter):
    if segmenter is None or mask.sum() < 2:
        return mask
    net, limit = segmenter
    probability = site_dim_mask.probability(net, image, mask)
    addition = probability > limit
    return mask | addition


def grow(mask, addition, logits, cutoff):
    if cutoff is None:
        return mask
    _, labels = cv.connectedComponents(
        (mask | (addition & (logits > cutoff))).astype("B")
    )
    return np.isin(labels, np.unique(labels[mask])) & (labels > 0)


def calibrate(wave, segmenter, examples):
    """Choose completion on simulated overlays, including a no-growth option."""
    if segmenter is None:
        return None
    net, limit = segmenter
    scores = dict.fromkeys([None, -2, -3, -4, -5, -6], 0.0)
    for image, target in examples:
        score, (x, y), logits = wave.model.response(image)
        if score <= wave.dim_limit:
            continue
        mask = wave.model.segment(image, x, y, logits)
        if mask is None or mask.sum() < 2:
            continue
        field = cv.resize(logits, mask.shape[::-1])
        addition = site_dim_mask.probability(net, image, mask) > limit
        truth = target > 0.5
        for cut in scores:
            pred = grow(mask, addition, field, cut)
            scores[cut] += 2 * (pred & truth).sum() / max(1, pred.sum() + truth.sum())
    return max(scores, key=scores.get)


def wave_options(image, wave, area_limit):
    model = wave.model
    score, (x, y), logits = model.response(image)
    result = {}
    if score <= min(wave.dim_limit, model.limit):
        return result, logits
    mask = model.segment(image, x, y, logits)
    if mask is None or not mask.any():
        return result, logits
    brightness = np.median(cv.cvtColor(image, cv.COLOR_BGR2GRAY)[mask])
    if score > model.limit and brightness <= model.max_median:
        result["wave"] = mask
    if score > wave.dim_limit and (
        brightness < model.brightness or score > 1.5 * model.limit
    ):
        result["conditional"] = mask
    if "conditional" in result or (score > model.limit and mask.sum() > area_limit):
        result["combined_surface"] = mask
    return result, logits


def proposals(image, pitch, wave, segmenter, area_limit, cutoff):
    blank = np.zeros(image.shape[:2], bool)
    result = {}
    if pitch is not None:
        for name, mask in zip(Pitch.names, pitch.options(image, blank), strict=True):
            if mask.any():
                result[name] = mask
    if wave is not None:
        options, logits = wave_options(image, wave, area_limit)
        result.update(options)
    if "pitch_margin" in result:
        result["unrestricted"] = result["completed"] = result["combined_surface"] = (
            result["pitch_margin"]
        )
    elif "combined_surface" in result:
        mask = result["combined_surface"]
        addition = complete(image, mask, segmenter)
        result["unrestricted"] = addition
        result["completed"] = grow(
            mask, addition, cv.resize(logits, mask.shape[::-1]), cutoff
        )
    return result


def area_maximum(wave, validation):
    limit = 0
    for image in validation:
        score, (x, y), logits = wave.model.response(image)
        if score > 0:
            mask = wave.model.segment(image, x, y, logits)
            if mask is not None:
                limit = max(limit, int(mask.sum()))
    return limit


def compare(images, previous, truth, pitch, wave, segmenter, area_limit, cutoff):
    result = {key: list(previous) for key in METHODS}
    for i, (image, row, target) in enumerate(zip(images, previous, truth, strict=True)):
        if row[2]:
            continue
        masks = proposals(image, pitch, wave, segmenter, area_limit, cutoff)
        for key, mask in masks.items():
            result[key][i] = (*row[:2], mask.sum(), row[3], (mask & target).sum())
    return result


def extend(root, previous, inventory, *, capture=None):
    from localization_metrics import load_mask

    from .data import load_normals, read

    result = {s: dict.fromkeys(METHODS, v["geometric"]) for s, v in previous.items()}
    if not inventory:
        return result
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    sizes = extent_sets.modes([extent_sets.proposals(im) for im in train[::8]])
    if len(sizes) != 2:
        return result
    parts = site_dim_span.bank(train, sizes)
    paths = sorted(root.glob("test/*/*.png"))
    images = np.stack([read(p) for p in paths])
    shape = images.shape[1:3]
    truth = [
        np.zeros(shape, bool)
        if p.parent.name == "good"
        else load_mask(root, p.parent.name, p, shape)
        for p in paths
    ]
    for s, (model, span) in inventory.items():
        pitch = Pitch.learn(span, train, val, s)
        if pitch is not None and capture is not None:
            capture[s] = pitch
        wave = WaveReview.from_region(
            model.boundary, model.population.radius, train, val, s
        )
        if wave is not None:
            wave.calibrate_dim(val)
        segmenter = site_dim_mask.learn(train, val, parts, span.dense[-1], s)
        area_limit, cutoff = 0, None
        if wave is not None:
            area_limit = area_maximum(wave, val)
            if parts:
                examples = site_dim_span.overlays(val, parts, span, model.boundary, 103)
                cutoff = calibrate(wave, segmenter, examples)
        print(root.name, s, "repeat calibration", area_limit, cutoff, flush=True)
        result[s] = compare(
            images,
            previous[s]["geometric"],
            truth,
            pitch,
            wave,
            segmenter,
            area_limit,
            cutoff,
        )
    return result
