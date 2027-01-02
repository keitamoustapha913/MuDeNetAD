"""Resample difficult healthy pixels in synthetic defect photos."""

import cv2 as cv
import numpy as np
import torch

from .shared_fine_decode import fit


def ring(mask):
    return (
        cv.dilate(mask.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
        & ~mask
    )


def sample(mask, rng, pool):
    # Consume exactly the same uniform draws as the original sampler.
    positive = rng.choice(np.flatnonzero(mask), 256)
    outside = rng.choice(np.flatnonzero(~mask), 768)
    if len(pool):
        # Reuse the uniform draws as ranks in the difficult subset.
        ranks = np.searchsorted(np.flatnonzero(~mask), outside[:384])
        outside[:384] = pool[ranks * len(pool) // (~mask).sum()]
    return np.concatenate([positive, outside])


def train(detail, images, truth, context, seed):
    args = detail, images, truth, context, seed
    prior = fit(*args)["joint"]

    def boundary(mask, x, rng):
        return sample(mask, rng, np.flatnonzero(ring(mask)))

    @torch.no_grad()
    def mined(mask, x, rng):
        candidates = np.flatnonzero(~mask)
        scores = prior(x).flatten()[candidates]
        highest = scores.topk(max(1, len(candidates) // 20)).indices.numpy()
        return sample(mask, rng, candidates[highest])

    return {
        "joint_prior": prior,
        "boundary": fit(*args, sample_indices=boundary)["joint"],
        "mined": fit(*args, sample_indices=mined)["joint"],
    }


@torch.no_grad()
def logits(detail, models, image, context):
    x = detail.inputs(image, context)
    return torch.stack([model(x).squeeze(-1) for model in models.values()])


def audit(rows, alarms, label):
    actual = correct = wrong = healthy = silent = 0
    for (kind, a, h, p), alert in zip(rows, alarms):
        if kind == "good":
            healthy += p
        if kind == label:
            actual += a
            correct += h
            wrong += p - h
            if not alert:
                silent += a
    return (
        actual,
        correct,
        wrong,
        healthy,
        silent,
        100 * correct / max(1, correct + wrong + healthy),
        100 * correct / max(1, actual),
    )
