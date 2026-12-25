"""Find the most stable crop for each previously validated context link."""

from dataclasses import dataclass

import numpy as np
import torch

from .landmark_pair import ViewNet


def crop(values, size, dx=0, dy=0):
    """Shift the observation window by up to one cell, reflecting at the boundary."""
    grid = values.reshape(-1, 24, 24)
    start = (24 - size) // 2 + 1
    padded = np.pad(grid, ((0, 0), (1, 1), (1, 1)), mode="reflect")
    x, y = start + dx, start + dy
    patch = padded[:, y : y + size, x : x + size].reshape(len(grid), -1)
    return patch - patch.mean(1, keepdims=True)


@dataclass
class StableView:
    net: ViewNet
    size: int
    scores: list

    @classmethod
    def fit(cls, train, labels, validation, expected, seed):
        models = []
        scores = []
        with torch.random.fork_rng(devices=[]):
            for size in (6, 8, 10, 12, 16, 20, 24):
                net = ViewNet.fit(crop(train, size), labels, seed)
                errors = []
                for dx, dy in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]:
                    labels_out = net.classify(crop(validation, size, dx, dy))
                    errors.append(int((labels_out != expected).sum()))
                scores.append({"size": size, "errors": errors})
                if errors[0] == 0:
                    models.append((sum(errors), size, net))
        if not models:
            return None
        _, size, net = min(models)
        return cls(net, size, scores)

    def classify(self, values):
        return self.net.classify(crop(values, self.size))
