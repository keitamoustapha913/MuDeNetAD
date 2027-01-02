"""Measure region sensitivity to small exposure shifts on healthy training photos."""

import numpy as np
import torch

from .shared_dense_attention import describe
from .shared_dense_identity import palette
from .shared_dense_regions import indices
from .shared_dense_tones import changes, main, render


def sensitivity(train, areas, centers, hist, levels):
    total = torch.zeros_like(hist[:, :1])
    for sign in (-1, 1):
        changed = np.clip(train + sign * levels / 127.5, -1, 1)
        _, shifted = describe(changed, centers, areas=areas)
        total += (shifted.sqrt() - hist.sqrt()).square().mean(1, keepdim=True) / 2
    return total


def compare(labels, train, images, nvalid, seed):
    areas = indices(labels)
    centers = palette(train, seed)
    bank, hist = describe(train, centers, areas=areas)
    observed, query = describe(images, centers, areas=areas)
    change, scale = changes(hist, query)
    scores = {}
    for levels in (1, 2, 4):
        extra = sensitivity(train, areas, centers, hist, levels)
        scores[f"shift_{levels}"] = render(
            bank,
            observed,
            areas,
            torch.eye(len(centers)),
            change / (scale + extra).sqrt(),
        )
    return scores, None


if __name__ == "__main__":
    main(compare)
