"""Learn absence by hiding one discovered component in healthy probability maps."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def describe(probability, segment, shape, scale):
    """Pool mass along and across a component axis, in units of its learned scale."""
    start, end = segment
    direction = end - start
    unit = direction / max(np.linalg.norm(direction), 1e-6)
    y, x = np.indices(probability.shape)
    xy = (np.stack((x, y), -1) + 0.5) * shape[::-1] / np.array(
        probability.shape[::-1]
    ) - start
    along = xy @ unit
    across = abs(xy @ np.array([-unit[1], unit[0]]))

    def histogram(distance, count):
        bins = np.clip((distance / (scale / 4)).astype(int), 0, count - 1)
        return np.bincount(bins.ravel(), weights=probability.ravel(), minlength=count)

    return np.r_[histogram(across, 24), histogram(along + 2 * scale, 48)].astype("f")


def examples(probabilities, pairs, shape, scale):
    """Use each surviving component as the reference for a matched intact/edited pair."""
    intact, edited = [], []
    for probability, pair in zip(probabilities, pairs, strict=True):
        for anchor, hidden in (pair, pair[::-1]):
            start, end = anchor
            direction = end - start
            origin = start + direction * (0.65 * scale / np.linalg.norm(direction))
            segment = np.stack([origin, end])
            mask = np.zeros(shape, "B")
            cv.line(mask, *np.rint(hidden).astype(int), 1, round(2 * scale))
            covered = cv.resize(
                mask.astype("f"), probability.shape[::-1], interpolation=cv.INTER_AREA
            )
            intact.append(describe(probability, segment, shape, scale))
            edited.append(describe(probability * (1 - covered), segment, shape, scale))
    return np.stack(intact), np.stack(edited)


@torch.random.fork_rng(devices=[])
def learn(intact, edited, seed, steps=250):
    torch.manual_seed(seed)
    x = torch.from_numpy(np.concatenate([intact, edited]))
    mean = x.mean(0)
    spread = x.std(0).clamp_min(1)
    x = ((x - mean) / spread).clamp(-5, 5)
    net = nn.Sequential(nn.Linear(x.shape[1], 32), nn.SiLU(), nn.Linear(32, 1))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
    target = (torch.arange(len(x)) >= len(intact)).float()
    for _ in range(steps):
        loss = nn.functional.binary_cross_entropy_with_logits(net(x).flatten(), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    net.eval()

    @torch.no_grad()
    def score(rows):
        z = ((torch.from_numpy(rows) - mean) / spread).clamp(-5, 5)
        return net(z).flatten().numpy()

    return score


def dim(intact, edited):
    """Match the total response after a deletion, preserving spatial proportions."""
    return intact * (
        edited.sum(1, keepdims=True) / intact.sum(1, keepdims=True).clip(min=1e-6)
    )


def train(intact, edited, seed):
    controls = np.concatenate([intact, dim(intact, edited)])
    # Keep both classes equally weighted after introducing the dim controls.
    score = learn(controls, np.concatenate([edited, edited]), seed)
    return score, np.percentile(score(edited), 5)


def fit(selected, pairs, scale, visibility, records, seed):
    validation, predict = visibility
    if not len(selected) or not len(validation) or scale <= 0:
        return None
    shape = selected[0].shape[:2]
    if pairs.shape[1:] != (2, 2, 2) or np.any(
        np.linalg.norm(pairs[:, :, 1] - pairs[:, :, 0], axis=2) == 0
    ):
        return None
    samples = examples(map(predict, selected), pairs, shape, scale)
    score, floor = train(*samples, seed)

    def features(p, r):
        return describe(p, r[2][0, 24, [5, -1]], shape, scale)

    healthy = np.stack(
        [features(p, r) for p, r in zip(validation, records, strict=True)]
    )
    limit = max(score(healthy).max(), floor)
    if np.median(score(samples[1])) <= limit:
        return None

    def missing(probability, record):
        return score(features(probability, record)[None])[0] > limit

    return missing
