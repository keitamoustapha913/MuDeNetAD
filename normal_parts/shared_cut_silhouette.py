"""Learn warning shapes from simulated surface damage and healthy examples."""

from collections.abc import Callable
from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_cut_texture as previous
from .shared_landmark_filter import Inspector as BaseInspector
from .shared_relief import pit


def thumbnail(mask):
    """Center a nonempty proposal without stretching its shorter dimension."""
    y, x = np.where(mask)
    height, width = np.ptp(y) + 1, np.ptp(x) + 1
    span = max(height, width)
    tile = np.zeros((span, span), "f")
    tile[y - y.min() + (span - height) // 2, x - x.min() + (span - width) // 2] = 1
    return cv.resize(tile, (16, 16), interpolation=cv.INTER_AREA)


@torch.random.fork_rng(devices=[])
def train(negative, positive, seed):
    torch.manual_seed(seed)
    x = torch.tensor(np.stack(negative + positive))[:, None]
    net = nn.Sequential(nn.Flatten(), nn.Linear(256, 24), nn.SiLU(), nn.Linear(24, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for step in range(250):
        a = torch.randint(len(negative), (24,))
        b = torch.randint(len(negative), len(x), (24,))
        ids = torch.cat((a, b))
        batch = x[ids].rot90(step % 4, (-1, -2))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(batch).flatten(), (ids >= len(negative)).float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def response(net, mask):
    z = torch.tensor(thumbnail(mask))
    return net(torch.stack([z.rot90(i) for i in range(4)])[:, None]).mean().item()


@dataclass
class Gate:
    score: Callable
    limit: float
    shape: nn.Module | None

    @classmethod
    def learn(cls, net, bank, validation, train_fields, val, seed):
        healthy = list(previous.healthy_regions(bank, validation, train_fields, val))
        if not healthy:
            return None
        cuts = list(previous.edited_regions(net, bank, seed + 1000, previous.cut.slit))
        if not cuts:
            return None
        negatives = [previous.texture(c, m) for c, m in healthy]
        classifier = previous.fit(
            negatives, [previous.texture(c, m) for c, m in cuts], seed
        )
        # Reuse cut proposals as counterexamples for the separate dent classifier.
        dents = [
            thumbnail(m)
            for _, m in previous.edited_regions(net, bank, seed + 2000, pit)
        ]
        shape = (
            train([thumbnail(m) for _, m in healthy + cuts], dents, seed)
            if dents
            else None
        )
        return cls(classifier, max(map(classifier, negatives)), shape)

    def accept(self, c, m):
        textured = self.score(previous.texture(c, m)) > self.limit
        dent = self.shape is not None and response(self.shape, m) > 0
        return {"texture": textured, "silhouette": dent, "joint": textured or dent}


class Check(previous.Check):
    gate_type = Gate
    methods = ("prior", "sorted", "texture", "silhouette", "joint")


@dataclass
class Inspector:
    base: BaseInspector
    check: Check | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            BaseInspector.learn(sources, images, valid, seed),
            Check.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior if self.check is None else self.check.options(image, prior)["joint"]
        )
