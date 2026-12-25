"""Learn unusual compositions by suppressing subsets of normal patch bags."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .patch_origin import inputs


class BagNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU()
        )
        self.decode = nn.Sequential(nn.Linear(24, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, bags):
        return self.decode(self.encode(bags).mean(1)).flatten()


def suppress(bags):
    # Draw a different direction and severity for each image. Keep the
    # number of patches unchanged, resampling only from that same image.
    n, m, d = bags.shape
    direction = torch.randn(n, d, 1)
    rank = (bags @ direction).squeeze(-1).argsort(1)
    size = torch.randint(m // 4, 3 * m // 4 + 1, (n, 1))
    take = rank.gather(1, (torch.rand(n, m) * size).long())
    return bags.gather(1, take[..., None].expand_as(bags))


def fit(bags, seed, steps=600):
    torch.manual_seed(seed)
    net = BagNet(bags.size(-1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    for _ in range(steps):
        sample = bags[
            torch.randint(len(bags), (32, 1)), torch.randint(bags.size(1), (32, 128))
        ]
        scores = net(torch.cat([sample, suppress(sample)]))
        loss = nn.functional.binary_cross_entropy_with_logits(
            scores, torch.arange(64).ge(32).float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@dataclass
class RegionBalance:
    labels: np.ndarray
    norm: list
    nets: list
    limits: np.ndarray | None

    @classmethod
    def learn(cls, origin, train, val, seed, features=inputs):
        if not origin.active:
            return None
        labels = origin.labels
        rng = np.random.default_rng(seed)
        x = np.stack([features(im) for im in train])
        nets = []
        norm = []
        for i in range(len(origin.codes)):
            v = x[:, labels == i]
            sample = v[:, rng.choice(v.shape[1], 512)]
            center = sample.mean((0, 1))
            scale = sample.std((0, 1)) + 0.001
            z = (sample - center) / scale
            mean = z.mean(1)
            precision = np.linalg.inv(np.cov(mean.T) + np.eye(mean.shape[1]) * 1e-4)
            norm.append((center, scale, precision))
            nets.append(fit(torch.from_numpy(z), seed))
        model = cls(labels, norm, nets, None)
        scores = np.stack(
            [model.score(v) for v in x] + [model.score(features(im)) for im in val]
        )
        model.limits = scores.max(0)
        return model

    @torch.no_grad()
    def score(self, x):
        values = []
        for i, (net, (center, scale, precision)) in enumerate(
            zip(self.nets, self.norm, strict=True)
        ):
            z = (x[self.labels == i] - center) / scale
            mu = z.mean(0)
            values.append([net(torch.from_numpy(z)[None]).item(), mu @ precision @ mu])
        return np.array(values)
