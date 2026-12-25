"""Learn local displacement and overlap from normal material profiles."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .span_break import inputs, traces


def synthesize(samples):
    batch = samples[torch.randint(len(samples), (64,))].clone()
    n, _, size = batch.shape
    col = torch.arange(size)[None]
    start = torch.randint(5, size - 20, (n, 1))
    length = torch.randint(2, 17, (n, 1))
    event = torch.randint(4, (n, 1))
    delta = torch.randn(n, 1).sign() * (0.35 + torch.rand(n, 1) * 0.95)
    section = (col >= start) & (col < start + length)
    after = col >= start
    # Positive cuts are offset, with or without a stretch of overlapping material.
    overlap = (event == 1) & section
    batch[:, 0] += overlap * delta.abs().clamp_max(1)
    batch[:, 1] += (event < 2) * delta * (after.float() - 0.5 * overlap.float())
    # Clutter or damage can also move the measured center for a short interval.
    noise = section & (event == 2)
    batch[:, 0] = torch.where(noise, torch.rand(n, 1) * 3, batch[:, 0])
    batch[:, 1] += noise * torch.randn(n, 1) * 4
    target = overlap | ((event == 0) & ((col - start).abs() <= 1))
    return inputs(batch), target.float()


def train_offset(samples, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.tensor(samples)
        net = nn.Sequential(
            nn.Conv1d(3, 16, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(16, 16, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(16, 1, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.008)
        for _ in range(500):
            batch, target = synthesize(x)
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(batch)[:, 0], target
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@dataclass
class Offset:
    gap: object
    net: nn.Module
    limit: float

    @classmethod
    def learn(cls, gap, val, rows, seed):
        data = (
            np.stack([traces(mask[:, gap.section]) for mask in gap.span.samples])
            / gap.width
        )
        model = cls(gap, train_offset(data, seed), 0)
        model.limit = max(
            0.0,
            max(
                float(model.scores(gap.sample(im, row)[1]).max())
                for im, row in zip(val, rows["val"], strict=True)
            ),
        )
        return model

    @torch.no_grad()
    def scores(self, mask):
        z = torch.tensor(traces(mask[:, self.gap.section])[None] / self.gap.width)
        return self.net(inputs(z))[0, 0].numpy()

    def predict(self, mask, frame, shape, *, require_material=True):
        s = self.gap.section
        scores = self.scores(mask)
        bad = scores > self.limit
        if not bad.any() or bad.all():
            return None
        trace = traces(mask[:, s])
        # A discontinuous center has no positional meaning inside a void.
        if require_material and np.median(trace[0, bad]) < self.gap.span.width[0]:
            return None
        center = trace[1]
        radius = np.maximum(self.gap.width, trace[0]) / 2
        patch = np.zeros_like(mask)
        patch[:, s] = bad[None] & (
            abs(np.arange(len(mask))[:, None] - center[None]) <= radius[None]
        )
        return frame.project(shape, patch)
