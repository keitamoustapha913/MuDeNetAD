"""Segment small defects in a moving strip after following its centerline."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def end_distance(length):
    t = np.arange(length)
    return np.minimum(t, t[::-1])


def features(obs):
    """Keep local deviations, typical cross-section and relative position."""
    profile = np.median(obs, axis=0).astype("f")
    frac = end_distance(len(obs)) / len(obs)
    return np.concatenate(
        [
            (obs - profile) / 32,
            np.broadcast_to(profile / 128 - 1, obs.shape),
            np.broadcast_to(frac[:, None, None], (*obs.shape[:2], 1)),
        ],
        axis=2,
    ).astype("f")


class StripNet(nn.Module):
    """Distinguish synthetic local damage from ordinary cross-section changes."""

    def __init__(self):
        super().__init__()
        layers = []
        channels = 7
        for width in [12, 16, 16, 12]:
            layers.extend(
                [
                    nn.Conv2d(channels, width, 3, padding=1),
                    nn.BatchNorm2d(width),
                    nn.SiLU(),
                ]
            )
            channels = width
        self.net = nn.Sequential(*layers, nn.Conv2d(channels, 1, 1))
        self.limits = np.ones(4)

    def forward(self, x):
        return self.net(
            x.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
        )[:, 0]

    @staticmethod
    def corrupt(z, y, x):
        def rand():
            return torch.rand(len(z), 1, 1)

        t = y - rand() * z.shape[1]
        u = x - rand() * z.shape[2] + (rand() - 0.5) * t * 0.4
        mask = (
            (t / (rand() * 18 + 3)) ** 2 + (u / (rand() * 6 + 1)) ** 2 < 1
        ).float() * (rand() > 0.25)
        mask = nn.functional.avg_pool2d(mask, 3, 1, 1, count_include_pad=False)
        bias = torch.randn(len(z), 1, 1, 3) * 2 + torch.randn(len(z), 1, 1, 1) * 2
        noise = torch.randn_like(z[:, :, :, :3]) * rand()[..., None] * 1.8
        z[:, :, :, :3] += (bias + noise) * mask[..., None]
        return mask

    @classmethod
    def learn(cls, seed, samples, steps=500):
        torch.manual_seed(seed)
        model = cls().to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        rng = np.random.default_rng(seed)
        n = 48
        examples = [features(x) for x in samples if len(x) >= n]
        if not examples:
            return None
        y, x = torch.from_numpy(np.mgrid[:n, : examples[0].shape[1]])
        for step in range(steps):
            if step == steps * 4 // 5:
                opt.param_groups[0]["lr"] = 0.0007
            batch = []
            for j in rng.integers(len(examples), size=32):
                a = examples[j]
                i = rng.integers(len(a) - n + 1)
                batch.append(a[i : i + n])
            z = torch.tensor(np.stack(batch))
            mask = cls.corrupt(z, y, x)
            loss = nn.functional.binary_cross_entropy_with_logits(
                model(z), mask, pos_weight=torch.tensor(3.0)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        model.calibrate(samples)
        return model

    @torch.no_grad()
    def field(self, obs):
        logits = self(torch.from_numpy(features(obs)[None]))[0].numpy()
        # The end of a strip often includes some of the attached material.
        # Estimate separate normal maxima in units of measured strip width.
        bins = (end_distance(len(obs)) // obs.shape[1]).clip(max=len(self.limits) - 1)
        return cv.blur(logits, (3, 7)), bins

    def calibrate(self, samples):
        for obs in samples:
            values, bins = self.field(obs)
            np.maximum.at(self.limits, bins, values.max(axis=1))

    def localize(self, path, obs, score):
        values, bins = self.field(obs)
        seeds = values > self.limits[bins, None]
        if not seeds.any():
            return False
        _, labels = cv.connectedComponents(np.uint8(values > 0))
        keep = np.isin(labels, np.unique(labels[seeds]))
        along, across = np.where(keep)
        rows = np.rint(path[along]).astype(int) + across - obs.shape[1] // 2
        score[rows.clip(0, score.shape[0] - 1), along] = 0.95
        return True
