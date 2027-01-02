"""Learn a spatial and color filter for recurring landmarks."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_inner_landmark as old


@torch.random.fork_rng(devices=[])
def fit_filter(patches, seed):
    """Learn positive, unit-sum weights with binary clean/edited supervision."""
    torch.manual_seed(seed)
    x = old.inputs(patches) + 1
    weights = nn.Parameter(torch.zeros(3, 21, 21))
    bias = nn.Parameter(torch.tensor(0.7))
    opt = torch.optim.Adam([weights, bias], lr=0.04)
    grid = torch.arange(-10, 11)
    xy = torch.stack(torch.meshgrid(grid, grid, indexing="ij"))
    target = torch.arange(64).ge(32).float()
    for step in range(300):
        batch = x[torch.randint(len(x), (32,))].rot90(step % 4, (-1, -2))
        center = torch.randn(32, 2, 1, 1) * 2
        axes = torch.rand(32, 2, 1, 1) * 4 + 3
        dark = (1 - (((xy - center) / axes) ** 2).sum(1, keepdim=True)).mul(4).sigmoid()
        changed = batch * (1 - dark * (0.2 + 0.65 * torch.rand(32, 1, 1, 1)))
        w = weights.flatten().softmax(0)
        preds = (bias - torch.cat([batch, changed]).flatten(1) @ w) * 20
        loss = nn.functional.binary_cross_entropy_with_logits(preds, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return weights.detach().flatten().softmax(0).reshape(3, 21, 21).numpy()


def locate(c, kernel):
    response = sum(
        cv.filter2D(channel, cv.CV_32F, w)
        for channel, w in zip(cv.split(c), kernel, strict=True)
    )
    y, x = np.ogrid[-40:40, -40:40]
    response[x * x + y * y >= 30**2] = np.inf
    point = np.unravel_index(response.argmin(), response.shape)
    return np.array(point), float(response[point])


@dataclass
class Filter:
    reference: old.Landmark
    kernel: np.ndarray
    floor: float

    @classmethod
    def learn(cls, reference, row, valid, seed):
        kernel = fit_filter([old.crop(c, old.detect(c)[0]) for c in row], seed)
        return cls(reference, kernel, min(locate(c, kernel)[1] for c in [*row, *valid]))

    @torch.no_grad()
    def outline(self, c, point, width):
        patch = old.crop(c, point)
        z = self.reference.net(old.inputs([patch]))[0, 0].numpy()
        return old.render(self.reference.template & (z > -1), point, width)

    def options(self, c, width):
        point, value = locate(c, self.kernel)
        result = {}
        if value < self.floor:
            result["joint"] = self.outline(c, point, width)
            result["aligned"] = self.outline(c, old.detect(c)[0], width)
        return result


@dataclass
class Comparison:
    reference: old.Check
    models: dict

    @classmethod
    def learn(cls, images, valid, seed):
        ref = old.Check.learn(images, valid, seed)
        if ref is None:
            return None
        row = old.collect(images, ref.parts)
        calibration = old.collect(valid, ref.parts)
        return cls(
            ref,
            {
                r: Filter.learn(model, row[r], calibration[r], seed)
                for r, model in ref.models.items()
            },
        )

    def options(self, image, prior):
        previous = self.reference.options(image, prior)["joint"]
        out = old.Check(self.reference.parts, self.models).options(
            image, prior, names=("aligned", "joint")
        )
        return {
            "prior": prior,
            "fixed": previous,
            "aligned": out["aligned"],
            "joint": out["joint"],
        }


@dataclass
class Inspector:
    base: old.previous.Inspector
    check: old.Check | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = old.previous.Inspector.learn(sources, images, valid, seed)
        comparison = Comparison.learn(images, valid, seed)
        check = (
            None
            if comparison is None
            else old.Check(comparison.reference.parts, comparison.models)
        )
        return cls(base, check)

    def predict(self, image):
        prior = self.base.predict(image)
        if self.check is None:
            return prior
        return self.check.options(image, prior, names=("aligned", "joint"))["joint"]
