"""Predict normal groups separately from dominant colors and remaining detail."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def describe(im):
    return cv.resize(im, (144, 144), interpolation=cv.INTER_AREA)


def split(train, labels):
    means = np.stack([train[labels == j].mean(0, dtype="f") for j in np.unique(labels)])
    variation = means.std(0).mean(2)
    strong = variation > 0.3 * variation.max()
    hidden = cv.dilate(strong.astype("uint8"), np.ones((5, 5), "uint8")).astype(bool)
    return means, variation, strong, hidden


def detail(images, hidden):
    gray = np.stack([cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in images]).astype("f")
    residual = gray - np.stack([cv.blur(im, (5, 5)) for im in gray])
    residual[:, hidden] = 0
    return torch.from_numpy(residual[:, None] / 20).clamp(-4, 4)


def fit(x, labels, seed, steps=300):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        y = torch.as_tensor(labels, dtype=torch.long)
        net = nn.Sequential(
            nn.Conv2d(1, 8, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 24, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveMaxPool2d((3, 3)),
            nn.Flatten(),
            nn.Linear(216, int(labels.max()) + 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            i = torch.randint(len(x), (16,))
            logits = net(x[i])
            loss = nn.functional.cross_entropy(logits, y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def score(net, x, means, strong, query):
    dist = np.stack(
        [np.square(query[:, strong] - m[strong]).mean((1, 2)) for m in means], 1
    )
    primary = dist.argmin(1)
    pred = torch.cat([net(batch) for batch in x.split(16)]).softmax(1).numpy()
    other = pred.copy()
    other[np.arange(len(query)), primary] = 0
    return np.stack(
        [
            other.max(1),
            1 - pred[np.arange(len(query)), primary],
            (pred.argmax(1) != primary).astype(float),
        ],
        1,
    )


def confident(scores, n):
    """Require validation agreement and familiar confidence in the rival group."""
    x = np.asarray(scores)
    if (
        n < 2
        or x.ndim != 2
        or x.shape[1] != 3
        or len(x) <= n
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid group comparisons")
    reference = x[:n]
    return (
        (reference[:, 2].max() == 0)
        & (x[n:, 2] > 0)
        & (x[n:, 0] >= 1 - reference[:, 1].max())
    )


def inspect(prior, train, validation, images, threshold=0.2):
    """Supplement blank masks with high-confidence color/detail conflicts."""
    from .discovery import appearance_modes

    train = np.stack([describe(im) for im in train])
    labels = appearance_modes(train)
    if len(np.unique(labels)) < 2:
        yield from prior
        return
    means, variation, strong, hidden = split(train, labels)
    if not strong.any() or hidden.all():
        yield from prior
        return
    controls = [describe(im) for im in validation]
    query = np.stack(controls + [describe(im) for im in images])
    clear = np.zeros_like(hidden)
    x = detail(train, clear)
    z = detail(query, clear)
    warnings = []
    for seed in (42, 7):
        net = fit(x, labels, seed)
        warnings.append(confident(score(net, z, means, strong, query), len(controls)))
    for mask, flag in zip(prior, np.logical_and(*warnings), strict=True):
        if mask.any() or not flag:
            yield mask
        else:
            yield cv.resize(variation, mask.shape[::-1]) > threshold * variation.max()
