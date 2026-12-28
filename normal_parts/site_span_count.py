"""Learn to distinguish complete mobile parts from incidental peaks."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import extent_dense


def sample(image, span):
    record = extent_dense.observe(image, span.dense)
    grid = record[2]
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    coords = grid.reshape(-1, grid.shape[-2], 2).astype("f")
    patches = cv.remap(gray, coords, None, cv.INTER_LINEAR).reshape(grid.shape[:-1])
    return patches[:, ::2, ::2].copy(), record


def views(image, span):
    for k in range(4):
        yield sample(np.ascontiguousarray(np.rot90(image, k)), span)


def fit(patches, seed, steps=250):
    """Use the first pair in healthy photographs as provisional positives."""
    data = torch.from_numpy(patches).float() / 128 - 1
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Conv2d(1, 8, 5, stride=2),
            nn.SiLU(),
            nn.Conv2d(8, 16, 3, stride=2),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(16 * 5 * 12, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        for _ in range(steps):
            batch = data[torch.randint(len(data), (16,))].flatten(0, 1).unsqueeze(1)
            scores = model(batch).reshape(16, -1)
            target = (torch.arange(scores.shape[1]) < 2).float().expand_as(scores)
            loss = nn.functional.binary_cross_entropy_with_logits(scores, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def rank(model, observations):
    x = torch.from_numpy(np.stack([p for p, _ in observations])).float() / 128 - 1
    scores = model(x.flatten(0, 1).unsqueeze(1)).reshape(x.shape[:2]).numpy()
    typical = np.median(np.sort(scores, axis=1), axis=0)
    return scores, typical[-3:-1]


def limit(pairs):
    third, second = np.asarray(pairs).T
    return max(third.max(), np.quantile(second, 0.05))


@dataclass
class SpanCount:
    model: nn.Module
    threshold: float

    @classmethod
    def learn(cls, train, validation, span, seed):
        patches = np.stack([sample(im, span)[0] for im in train])
        model = fit(patches, seed)
        pairs = [rank(model, list(views(im, span)))[1] for im in validation]
        return cls(model, limit(pairs))

    def surplus(self, image, span, *, observations=None):
        if observations is None:
            observations = list(views(image, span))
        scores, pair = rank(self.model, observations)
        if pair[0] <= self.threshold:
            return None
        mask = np.zeros(image.shape[:2], bool)
        for k, (p, (_, record)) in enumerate(zip(scores, observations, strict=True)):
            order = np.argsort(-p)
            ranked = (p[order], record[1][order], record[2][order])
            # The multi-view count already established a surplus.
            oriented = extent_dense.outline(
                np.rot90(image, k).shape[:2],
                ranked,
                (*span.limits[:2], -np.inf),
                span.dense[-1],
            )
            mask |= np.rot90(oriented, -k)
        return mask
