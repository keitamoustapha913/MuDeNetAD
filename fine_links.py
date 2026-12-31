"""Learn whether adjacent fine tiles lie on opposite sides of a defect."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fine_context import FineContext, corrupt, negative_loss


def edge_loss(edges, truth):
    # Right and down edges respectively. Padded output positions have no target.
    terms = []
    for channel, axis in enumerate((-1, -2)):
        target = truth.diff(dim=axis).abs()
        valid = edges[:, channel : channel + 1].narrow(axis, 0, target.size(axis))
        terms.append(
            F.binary_cross_entropy_with_logits(
                valid, target, pos_weight=truth.new_tensor(20.0)
            )
        )
    return sum(terms) / 2


class BoundaryNet(FineContext):
    def __init__(self):
        super().__init__()
        # Preserve the initial detector weights and the synthetic sample stream.
        with torch.random.fork_rng(devices=[]):
            self.boundary = nn.Conv2d(8, 2, 1)

    def forward(self, image, mean, scale):
        dev = ((image - mean) / scale).clamp(-8, 8)
        x = torch.cat([image * 2 - 1, dev, scale * 4], 1)
        features = self.layers[:-1](x)
        return self.layers[-1](features), self.boundary(features)

    @classmethod
    def fit(cls, train, seed, steps=500, *, weight=0.5):
        x = torch.tensor(train, dtype=torch.float32) / 255
        n, h, w, _ = x.shape
        side = 24
        if n < 2 or min(h, w) < side:
            raise ValueError("Need at least two grids of size 24 or larger")
        scale, mean = torch.std_mean(x, dim=0, unbiased=False)
        scale = scale.clamp_min(0.025)

        def offsets(size):
            return torch.randint(size - side + 1, (12, 1, 1)) + torch.arange(side)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = cls()
            opt = torch.optim.AdamW(model.parameters(), lr=0.004)
            for _ in range(steps):
                y, z = offsets(h).transpose(1, 2), offsets(w)
                clean = x[torch.randint(n, (12, 1, 1)), y, z].permute(0, 3, 1, 2)
                changed, truth = corrupt(clean)
                a, b = mean[y, z].permute(0, 3, 1, 2), scale[y, z].permute(0, 3, 1, 2)
                pred, edges = model(changed, a, b)
                healthy, _ = model(clean, a, b)
                loss = F.binary_cross_entropy_with_logits(
                    pred, truth, pos_weight=torch.tensor(5.0)
                )
                loss = (
                    loss
                    + 0.1 * negative_loss(healthy, "hard")
                    + weight * edge_loss(edges, truth)
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        model.register_buffer("reference", mean.permute(2, 0, 1))
        model.register_buffer("spread", scale.permute(2, 0, 1))
        return model.eval()

    @torch.no_grad()
    def maps(self, data):
        for batch in torch.as_tensor(data).split(4):
            x = batch.permute(0, 3, 1, 2).float() / 255
            scores, edges = self(
                x, self.reference.expand_as(x), self.spread.expand_as(x)
            )
            yield from zip(scores[:, 0].numpy(), edges.numpy(), strict=True)

    def fields(self, data):
        return np.stack([score for score, _ in self.maps(data)])


def regions(support, edges=None):
    h, w = support.shape
    if edges is None:
        return cv.connectedComponents(support.astype("uint8"), connectivity=4)[1]
    if edges.shape != (2, h, w):
        raise ValueError("Expected right and down scores per tile")
    grid = np.zeros((2 * h - 1, 2 * w - 1), np.uint8)
    grid[::2, ::2] = support
    grid[::2, 1::2] = support[:, :-1] & support[:, 1:] & (edges[0, :, :-1] <= 0)
    grid[1::2, ::2] = support[:-1] & support[1:] & (edges[1, :-1] <= 0)
    return cv.connectedComponents(grid, connectivity=4)[1][::2, ::2]


def expand(scores, limit, cutoff, edges=None):
    seeds = scores > limit
    if not seeds.any():
        return np.zeros_like(seeds)
    ids = regions((scores > cutoff) | seeds, edges)
    keep = np.zeros(ids.max() + 1, bool)
    keep[ids[seeds]] = True
    return keep[ids]
