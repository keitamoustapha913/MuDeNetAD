"""Separate missing spans from small breaks and implausibly short assemblies."""

import cv2 as cv
import numpy as np
import torch

from .site_gap import crop, learn, missing


def trace(patch, width):
    """Look for a continuous bright run even when its color is unfamiliar."""
    gray = cv.cvtColor(patch, cv.COLOR_BGR2GRAY)
    length = gray.shape[1]
    area = gray > 2 * np.percentile(gray, 40)
    runs = cv.morphologyEx(
        area.astype("uint8"),
        cv.MORPH_OPEN,
        np.ones((1, max(1, round(length * 0.15))), "uint8"),
    )
    _, labels, stats, _ = cv.connectedComponentsWithStats(runs)
    if len(stats) < 2 or stats[1:, 2].max() < 0.75 * length:
        return np.zeros_like(area)
    group = labels == (1 + stats[1:, 2].argmax())
    y, x = np.ogrid[: gray.shape[0], :length]
    present = np.flatnonzero(group.any(0))
    center = np.interp(
        x, present, [np.median(np.flatnonzero(group[:, i])) for i in present]
    )
    return np.abs(y - center) < width / 2


@torch.no_grad()
def evidence(model, im, width=None):
    found, net = model
    data = crop(im, *found)
    if data is None:
        return None
    patch, left, starts, heights = data
    length = patch.shape[1]
    logits = net(torch.tensor(patch, dtype=torch.float32) / 127.5 - 1)
    fg = cv.morphologyEx(
        (logits[..., 1] > logits[..., 0]).numpy().astype("uint8"),
        cv.MORPH_OPEN,
        np.ones((3, 3), "uint8"),
    )
    occ = fg.any(0)
    margin = length // 4
    stats = [length, float(occ.mean()), float(occ[margin : length - margin].mean())]
    if width is None:
        return stats, float(np.median(fg.sum(0)))
    path = trace(patch, width) if stats[1] < 0.5 else np.zeros_like(fg, bool)
    stats.append(bool(path.any()))
    _, area = missing(np.zeros_like(fg, bool), starts, heights)
    proposal = np.zeros(im.shape[:2], bool)
    view = proposal.T if found[1] else proposal
    view[:, left : left + length] = area
    other = np.zeros_like(proposal)
    view = other.T if found[1] else other
    view[:, left : left + length] = path
    return stats, proposal, other


def calibrate(model, validation):
    sample = [e for im in validation if (e := evidence(model, im)) is not None]
    if len(sample) < 0.8 * len(validation) or not sample:
        return None
    return np.min([e[0] for e in sample], 0).tolist() + [
        float(np.median([e[1] for e in sample]))
    ]


def decision(values, limits, method="both"):
    if values is None or limits is None:
        return None
    if method in ("both", "short", "unverified") and values[0] < limits[0] / 2:
        return "scene"
    if method == "short":
        return None
    i = 2 if method == "middle" else 1
    if values[i] < limits[i] / 2:
        return "trace" if method == "both" and values[3] else "span"
    return None


def inspect(train, validation, photos, prior, seed):
    model = learn(train, seed)
    if model is None:
        return list(prior)
    limits = calibrate(model, validation)
    if limits is None:
        return list(prior)
    out = []
    for im, old in zip(photos, prior, strict=True):
        e = evidence(model, im, limits[3])
        action = decision(e[0] if e else None, limits)
        if action == "scene":
            out.append(np.ones_like(old, bool))
        elif action == "trace":
            out.append(e[2])
        elif action == "span":
            out.append(e[1])
        else:
            out.append(old)
    return out
