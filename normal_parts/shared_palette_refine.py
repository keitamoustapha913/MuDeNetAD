"""Refine existing outlines with color evidence calibrated on artificial edits."""

import cv2 as cv
import numpy as np
import torch

from .shared_local_palette import connected, features, samples, smooth


def cutoff(scores, labels, precision=0.95):
    """Lowest nonnegative logit reaching target precision, keeping ties intact."""
    score = np.asarray(scores).ravel()
    target = np.asarray(labels).ravel()
    ids = np.flatnonzero(score > 0)
    if not len(ids):
        return np.inf
    ids = ids[np.argsort(-score[ids])]
    values = score[ids]
    ends = np.r_[values[:-1] != values[1:], True]
    good = np.cumsum(target[ids]) >= precision * np.arange(1, len(ids) + 1)
    if not (ends & good).any():
        return np.inf
    return float(values[ends & good][-1])


def rim(scores):
    """Select the predicted foreground pixels next to rejected pixels."""
    background = (scores <= 0).float()
    adjacent = torch.nn.functional.max_pool2d(background, 3, 1, 1) > 0
    return (scores > 0) & adjacent


@torch.no_grad()
def calibrate(ref, models, images):
    limits = {}
    for seed, model in models.items():
        x, y = samples(ref, images, seed + 1000)
        scores = torch.cat([model(part)[:, 0] for part in x.split(16)])
        boundary = rim(scores)
        limits[seed] = cutoff(scores[boundary].numpy(), y[boundary].numpy())
    return limits


@torch.no_grad()
def candidates(image, ref, limits, models, levels):
    gaps = ref.gaps(image)
    local = smooth(gaps)[1]
    seeds = local > limits[1]
    if not seeds.any():
        for seed in models:
            yield seed, (seeds, seeds, seeds)
        return
    x = torch.from_numpy(features(image, gaps))[None]
    direct = connected(local > limits[1] * 0.5, seeds)
    for seed, model in models.items():
        scores = model(x)[0, 0].numpy()
        outline = connected(scores > 0, seeds)
        yield seed, (outline, direct, outline & (scores >= levels[seed]))


def refine(prior, outline, direct, strong):
    overlap = prior & outline
    if not overlap.any():
        return dict.fromkeys(("touch", "agreement", "confident", "edge"), prior)
    touching = connected(outline, overlap)
    border = cv.dilate(prior.astype("B"), np.ones((3, 3), "B")) > 0
    return {
        "touch": prior | touching,
        "agreement": prior | (touching & direct),
        "confident": prior | (touching & strong),
        "edge": prior | (touching & strong & border),
    }


def variants(prior, outline, direct, strong):
    return {
        "prior": prior,
        "union": prior | outline,
        "empty": prior if prior.any() else outline,
        **refine(prior, outline, direct, strong),
    }
