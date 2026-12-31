"""Learn which positions are empty from incomplete unordered sets of healthy items."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn

from normal_parts import conserved_types as types
from normal_parts.live_grid import restore
from role_territory import Territory, ordered


class Missing(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU()
        )
        self.decode = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, n))

    def forward(self, x, present):
        return self.decode((self.encode(x) * present.unsqueeze(-1)).sum(1))


@torch.random.fork_rng(devices=[])
def learn(layouts, seed, steps=400):
    torch.manual_seed(seed)
    x = torch.as_tensor(layouts, dtype=torch.float32)
    n = x.shape[1]
    model = Missing(n)
    opt = torch.optim.AdamW(model.parameters(), lr=0.005)
    for _ in range(steps):
        sample = x[torch.randint(len(x), (128,))]
        k = torch.randint(1, n, (128, 1))
        keep = torch.rand(128, n).argsort(1) < k
        loss = nn.functional.binary_cross_entropy_with_logits(
            model(sample, keep), (~keep).float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def assignment(centers, visible):
    out = np.ones(len(centers), bool)
    out[linear_sum_assignment(cdist(visible, centers))[1]] = False
    return out


@dataclass
class Shortage:
    roles: Territory
    net: Missing

    @classmethod
    def fit(cls, small, held, seed):
        roles = Territory.fit(small, held, seed)
        if roles is None:
            return None
        points = np.stack(
            [
                types.peaks(im, roles.mask, roles.radius)[: roles.count, 1:]
                for im in small
            ]
        )
        z = (ordered(points, roles.axis) - roles.centers.mean(0)) / roles.radius
        return cls(roles, learn(z, seed))

    @torch.no_grad()
    def missing(self, visible):
        roles = self.roles
        z = (visible - roles.centers.mean(0)) / roles.radius
        x = torch.tensor(z, dtype=torch.float32)[None]
        pred = self.net(x, torch.ones(x.shape[:2], dtype=torch.bool))[0]
        return pred.numpy() > 0

    def options(self, image, area):
        if not area:
            return {}
        r = self.roles
        peaks = types.peaks(types.thumbnail(image), r.mask, r.radius)
        visible = peaks[peaks[:, 0] > r.threshold, 1:]
        if not 0 < len(visible) < r.count:
            return {}
        nearest = assignment(r.centers, visible)
        missing = self.missing(visible)
        y, x = np.indices(r.mask.shape)
        d = ((np.stack([x, y], -1)[..., None, :] - visible) ** 2).sum(-1)
        free = d.min(-1) > r.radius**2
        owner = r.prob.argmax(0)
        missing_field = missing[owner]
        options = {
            "nearest": nearest[owner] & r.mask,
            "neural": missing_field & r.mask,
            "unoccupied": free & r.mask,
            "trim": free & missing_field & r.mask,
            "observed": free & missing_field & (r.empirical.sum(0) > 0),
        }
        return {k: restore(v, image.shape[:2]) for k, v in options.items()}

    def predict(self, image, prior):
        return self.options(image, int(prior.sum())).get("trim", prior)
