"""Estimate multiple plausible center appearances from surrounding regions."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from context_density import project
from context_region import regions
from texture_relation import neighborhoods


def features(image):
    rings = neighborhoods(image)
    h, w = rings.shape[:2]
    y, x = np.mgrid[:h, :w].astype("f")
    return torch.from_numpy(
        np.concatenate([rings.reshape(h, w, 18), np.stack([y / h, x / w], -1)], -1)
    )


class Material(nn.Module):
    def __init__(self, bank, context):
        super().__init__()
        self.register_buffer("center", bank.mean(0))
        self.register_buffer("scale", bank.std(0).clamp_min(0.001))
        self.context = context
        self.net = nn.Sequential(
            nn.Linear(14, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 8 * 13),
        )

    def forward(self, rows):
        normalized = (rows - self.center) / self.scale
        inputs = normalized[..., 6:].clone()
        if not self.context:
            inputs[..., :12] = 0
        predictions = self.net(inputs).unflatten(-1, (8, 13))
        weights = predictions[..., 0].log_softmax(-1)
        means = predictions[..., 1:7]
        spread = F.softplus(predictions[..., 7:]) + 0.025
        error = (normalized[..., :6].unsqueeze(-2) - means) / spread
        distance = error.square().sum(-1) * 0.5
        logjoint = weights - distance - spread.log().sum(-1)
        return -logjoint.logsumexp(-1)


@torch.random.fork_rng(devices=[])
def fit(bank, seed, context, steps=1100):
    torch.manual_seed(seed)
    net = Material(bank, context)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(steps):
        x = bank[torch.randint(len(bank), (512,))]
        loss = net(x).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def field(net, view):
    return cv.blur(net(view).numpy(), (3, 3))


def strongest(plane, level, shape):
    labels, mass = regions(plane, level)
    i = int(mass.argmax())
    mask = labels == i if i else np.zeros(plane.shape, bool)
    return float(mass[i]), project(mask, shape)


class Rule:
    def __init__(self, held):
        self.level = float(np.quantile(held, 0.995))
        self.limit = float(max(regions(f, self.level)[1].max() for f in held))

    def predict(self, plane, shape):
        value, mask = strongest(plane, self.level, shape)
        return mask if value > self.limit else np.zeros(shape, bool)
