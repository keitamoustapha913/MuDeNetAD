"""Measure unusual combinations of visual words in overlapping neighborhoods."""

import torch
from torch.nn import functional as F

from .shared_pairs import Alarm

SIZES = (1, 5, 11)
NAMES = ("pixel", "medium", "wide", "diagonal", "joint")


def local(bank, size):
    grid = bank.transpose(1, 2).reshape(len(bank), -1, 32, 32)
    return (
        F.avg_pool2d(grid, size, 1, size // 2, count_include_pad=False)
        .flatten(2)
        .permute(2, 0, 1)
    )


class Window:
    def __init__(self, bank, size):
        self.size = size
        x = local(bank, size)
        self.center = x.mean(1, keepdim=True)
        x = x - self.center
        cov = x.mT @ x / len(bank)
        var = cov.diagonal(dim1=-2, dim2=-1)
        # Shared regularization for both the correlated and independent models.
        floor = var.mean(1).clamp_min(var.mean()).clamp_min(1e-10) * 0.1
        var.add_(floor[:, None])
        self.scale = var.sqrt()[:, None]
        self.factor = torch.linalg.cholesky(cov)

    def errors(self, bank):
        x = local(bank, self.size) - self.center
        residual = torch.linalg.solve_triangular(self.factor, x.mT, upper=False)
        return torch.stack(((x / self.scale).norm(dim=2).T, residual.norm(dim=1).T), 1)


class Windows:
    def __init__(self, train, valid):
        self.models = [Window(train, size) for size in SIZES]
        e = self.errors(valid[::2])
        self.center = e.mean(0)
        sd = e.std(0, unbiased=False)
        self.scale = sd.maximum(sd.mean(-1, keepdim=True)).clamp_min(1e-5)
        self.rule = Alarm(self.fields(valid[1::2]))

    def errors(self, bank):
        return torch.stack([model.errors(bank) for model in self.models], 2)

    def fields(self, bank):
        z = (self.errors(bank) - self.center) / self.scale
        v = torch.cat((z[:, 1], z.amax(2)), 1)
        return F.avg_pool2d(
            v.reshape(len(bank), len(NAMES), 32, 32), 3, 1, 1, count_include_pad=False
        )

    def predict(self, sample, shape):
        return dict(self.rule.masks(self.fields(sample[None])[0], shape, NAMES))

    def review(self, sample, prior):
        """Use a medium-scale warning when present, preserving the prior otherwise."""
        return self.predict(sample, prior.shape).get("medium", prior)
