"""Calibrate aligned strip candidates using evidence along their length."""

import cv2 as cv
import numpy as np
import torch

from . import site_strand, site_thread


@torch.no_grad()
def evidence(image, lines, paired, net):
    """Compare the edge pair alone with support from the learned pixel outline."""
    positive = np.flatnonzero(paired > 0)
    scores = np.zeros((3, len(lines)), dtype=np.float64)
    scores[0] = paired
    if len(positive):
        patches = np.stack(
            [site_strand.patch(image, lines[i].reshape(2, 2))[0] for i in positive]
        )
        field = net(torch.from_numpy(patches)).sigmoid().numpy()[:, 0]
        peaks = field[:, :, 32:-32].max(1)
        scores[1, positive] = paired[positive].astype(float) * peaks.mean(1)
        scores[2, positive] = paired[positive] * np.quantile(peaks, 0.1, axis=1)
    return scores


def calibrate(images, models, nets):
    """Score each healthy photo with both starts, sharing the segment extraction."""
    limits = {s: np.zeros(3) for s in models}
    for image in images:
        lines = site_thread.segments(image)
        if not len(lines):
            continue
        ref = next(iter(models.values()))[0]
        features = site_thread.describe(image, lines, ref)
        for seed, model in models.items():
            paired = site_thread.paired(model[3], lines, features)
            candidates = evidence(image, lines, paired, nets[seed])
            limits[seed] = np.maximum(limits[seed], candidates.max(1))
    return limits


NAMES = ("pair_limit", "pair_average", "pair_continuity", "pair_union")


def options(model, net, limits, image, prior):
    if prior.any():
        return [prior] * len(NAMES)
    ref, _, _, response, _ = model
    lines = site_thread.segments(image)
    if not len(lines):
        return [prior] * len(NAMES)
    features = site_thread.describe(image, lines, ref)
    paired = site_thread.paired(response, lines, features)
    return review(model, net, limits, image, prior, lines, paired)


def review(model, net, limits, image, prior, lines, paired):
    scores = evidence(image, lines, paired, net)
    outputs = []
    proposals = {}
    for row, limit in zip(scores, limits, strict=True):
        best = row.argmax()
        if row[best] <= limit:
            outputs.append(prior)
            continue
        if best not in proposals:
            trace = site_thread.trace(lines, best, prior.shape, paired)
            proposals[best] = site_strand.options(model, net, image, prior, trace)[-1]
        outputs.append(proposals[best])
    return [*outputs, outputs[0] if outputs[0].any() else outputs[2]]


def insertion_scores(images, models, nets, limits, rng):
    """Measure full detection and outlining, including misses, for the line stage."""
    rows = {s: [] for s in models}
    ref = next(iter(models.values()))[0]
    for original in images:
        image, ends, width = site_thread.insert(original, rng)
        truth = np.zeros(image.shape[:2], "B")
        cv.line(truth, *ends, 1, width)
        empty = np.zeros_like(truth, bool)
        lines = site_thread.segments(image)
        features = site_thread.describe(image, lines, ref)
        for s, model in models.items():
            paired = (
                site_thread.paired(model[3], lines, features)
                if len(lines)
                else np.empty(0)
            )
            if paired.max(initial=0) > model[4]:
                trace = site_thread.trace(lines, paired.argmax(), truth.shape, paired)
                old = site_strand.options(model, nets[s], image, empty, trace)[-1]
                masks = [old] * (len(NAMES) + 1)
            elif paired.max(initial=0) > 0:
                masks = [
                    empty,
                    *review(model, nets[s], limits[s], image, empty, lines, paired),
                ]
            else:
                masks = [empty] * (len(NAMES) + 1)
            rows[s].append(
                [
                    200 * (mask & truth).sum() / (mask.sum() + truth.sum())
                    for mask in masks
                ]
            )
    return {s: np.asarray(v).reshape(-1, len(NAMES) + 1) for s, v in rows.items()}
