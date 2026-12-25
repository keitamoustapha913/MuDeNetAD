"""Discover discrete size relationships from normal palette observations."""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn

from .palette import regions


def sizes(mask, window, centers):
    points, areas = regions(mask, window)
    if len(points) < len(centers):
        return None
    _, order = linear_sum_assignment(cdist(centers, points))
    return areas[order]


def other_mean(values):
    """Predict only the other regions. Never include the input in the target."""
    return (values.sum(1, keepdim=True) - values) / (values.shape[1] - 1)


class SharedSize(nn.Module):
    """A radial basis network with one discrete code per observed region."""

    def __init__(self, x, count):
        super().__init__()
        initial = torch.quantile(x, (torch.arange(count) + 0.5) / count)
        self.centers = nn.Parameter(initial)
        self.decode = nn.Parameter(initial.clone())

    def forward(self, x):
        return -((x[..., None] - self.centers) ** 2)

    @classmethod
    def learn(cls, areas, seed):
        if len(areas) < 8 or np.shape(areas)[1] < 2:
            return None
        # Square roots put area on a linear pixel scale. A separate origin
        # for each slot discounts persistent perspective differences.
        x = torch.tensor(np.sqrt(areas), dtype=torch.float32)
        x = x[np.random.default_rng(seed).permutation(len(x))]
        origin = x[::2].mean(0)
        scale = x[::2].std().clamp_min(1.0)
        x = (x - origin) / scale
        train, holdout = x[::2], x[1::2]
        target = other_mean(train)
        goal = other_mean(holdout)
        scores = []
        models = []
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            for count in range(1, int(np.sqrt(len(train))) + 1):
                model = cls(train, count)
                opt = torch.optim.AdamW(model.parameters(), lr=0.025)
                for step in range(150):
                    noisy = train + torch.randn_like(train) / scale
                    weights = (model(noisy) * (10 + step)).softmax(-1)
                    loss = (
                        (weights * (model.decode - target[..., None]) ** 2)
                        .sum(-1)
                        .mean()
                    )
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    # Penalize a prediction that changes with one pixel of
                    # measurement uncertainty on the held-out normal views.
                    probe = holdout[:, :, None] + torch.tensor([-1.0, 1.0]) / scale
                    pred = model.decode[model(probe).argmax(-1)]
                    error = ((pred - goal[:, :, None]) ** 2).mean((1, 2))
                    instability = (pred[:, :, 0] - pred[:, :, 1]).square().mean(1)
                    # A shared code must agree across the regions in a view.
                    # Reject extra codes with no held-out observations.
                    ids = model(holdout).argmax(-1)
                    mismatch = (ids != ids.mode(1, keepdim=True).values).float().mean(1)
                    scores.append(
                        (error + instability + mismatch).numpy()
                        if ids.unique().numel() == count
                        else np.full(len(holdout), np.inf)
                    )
                    models.append(model)
        losses = np.stack(scores)
        best = losses.mean(1).argmin()
        # Prefer the smallest codebook within one standard error of the best.
        limit = losses[best].mean() + losses[best].std() / np.sqrt(len(holdout))
        selected = np.flatnonzero(losses.mean(1) <= limit)[0]
        model = models[selected].eval()
        model.register_buffer("origin", origin)
        model.register_buffer("scale", scale)
        model.losses = losses.mean(1)
        return model

    @property
    def count(self):
        return len(self.centers)

    @torch.no_grad()
    def identify(self, areas):
        x = torch.tensor(np.sqrt(areas), dtype=torch.float32)
        return self((x - self.origin) / self.scale).argmax(-1).numpy()

    def prototypes(self, areas, measurements):
        """Transfer variant identities to another measurement of the same regions."""
        types = self.identify(areas)
        groups = [measurements[types == i] for i in range(self.count)]
        if any(len(group) == 0 for group in groups):
            return None
        return np.sort([np.median(group) for group in groups])
