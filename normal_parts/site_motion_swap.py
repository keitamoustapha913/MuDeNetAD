"""Learn whether a tracked component and its surrounding scene belong together."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import pose, translate


def prototypes(detector):
    palette = detector.palette
    return np.exp(
        -np.linalg.norm(palette[:, None] - palette[None, :], axis=2)
        / detector.bandwidth
    )


def training_codes(detector, train):
    scene = prototypes(detector)
    modes = [
        detector.global_code(translate(im, pose(im, detector.template))).argmax()
        for im in train
    ]
    return np.stack([scene[modes], *[a.conf for a in detector.atlases]], 1).astype("f")


def validation_codes(detector, validation):
    scene = prototypes(detector)
    out = []
    for image in validation:
        im = translate(image, pose(image, detector.template))
        codes, _ = detector.encode(im)
        _, evidence = detector.variant_evidence(im)
        codes[0] = scene[evidence.argmax()]
        out.append(codes)
    return np.stack(out).astype("f")


class Compatibility(nn.Module):
    """Score each local observation against the scene, sharing weights across parts."""

    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width * 2, 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )

    def forward(self, scene, local):
        context = scene[:, None].expand_as(local)
        return self.net(torch.cat([context, local], -1)).squeeze(-1)


@dataclass
class SwapDecision:
    model: Compatibility
    limit: torch.Tensor

    @torch.no_grad()
    def __call__(self, codes):
        x = torch.as_tensor(codes, dtype=torch.float32)
        flag = self.model(x[:, 0], x[:, 1:]) > self.limit
        return np.pad(flag.numpy(), ((0, 0), (1, 0)))


@torch.random.fork_rng(devices=[])
def fit(train, val, seed, *, shuffled=False, steps=400):
    torch.manual_seed(seed)
    x = torch.as_tensor(train, dtype=torch.float32)
    order = torch.randperm(len(x))
    scene = x[order, 0] if shuffled else x[:, 0]
    net = Compatibility(x.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    for _ in range(steps):
        ids, donors = torch.randint(len(x), (2, 128))
        real = net(scene[ids], x[ids, 1:])
        swapped = net(scene[ids], x[donors, 1:])
        loss = F.softplus(real).mean() + F.softplus(-swapped).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        healthy = torch.as_tensor(np.concatenate([train, val]), dtype=torch.float32)
        limit = net(healthy[:, 0], healthy[:, 1:]).amax(0).clamp_min(0)
    return SwapDecision(net.eval(), limit)
