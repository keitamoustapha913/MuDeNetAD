"""Localize interruptions with a confidence-aware material profile."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.ndimage import binary_propagation
from torch import nn

from .span_break import inputs, traces


def profile(mask, width):
    trace = traces(mask) / width
    reliable = trace[0] >= 0.5
    x = np.arange(trace.shape[1])
    if reliable.any():
        trace[1] = np.interp(x, x[reliable], trace[1, reliable])
    else:
        trace[1] = 0
    return trace


def augment(samples):
    batch = samples[torch.randint(len(samples), (64,))].clone()
    n, _, size = batch.shape
    x = torch.arange(size)[None]
    start = torch.randint(3, size * 2 // 3, (n, 1))
    end = start + torch.randint(1, size // 3, (n, 1))
    interval = (x >= start) & (x < end)
    event = torch.randint(5, (n, 1))
    gap = (event == 0) & interval
    batch[:, 0] = torch.where(gap, torch.rand(n, size) * 0.45, batch[:, 0])
    shift = torch.randn(n, 1).sign() * (0.35 + torch.rand(n, 1))
    overlap = (event == 1) & interval
    batch[:, 0] += overlap * shift.abs().clamp_max(1)
    batch[:, 1] += (
        shift
        * ((event == 1) | (event == 2))
        * ((x >= start).float() - 0.5 * overlap.float())
    )
    step = (event == 2) & ((x - start).abs() <= 1)
    # A transient excursion returns to its starting point, unlike a cut.
    clutter = (event == 3) & interval
    batch[:, 0] += clutter * torch.rand(n, 1) * 2
    batch[:, 1] += clutter * torch.randn(n, 1) * 3
    return inputs(batch).clamp_max(3), torch.stack([gap, overlap | step], 1).float()


def fit(samples, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv1d(3, 16, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(16, 16, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(16, 2, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.008)
        for _ in range(500):
            x, target = augment(samples)
            loss = nn.functional.binary_cross_entropy_with_logits(net(x), target)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@dataclass
class Profile:
    gap: object
    net: nn.Module
    limits: np.ndarray

    @classmethod
    def learn(cls, gap, val, rows, seed):
        data = np.stack(
            [profile(m[:, gap.section], gap.width) for m in gap.span.samples]
        )
        if data.shape[-1] < 12:
            return None
        model = cls(gap, fit(torch.tensor(data), seed), np.zeros(2))
        for image, row in zip(val, rows["val"], strict=True):
            mask = gap.sample(image, row)[1]
            scores = model.score(profile(mask[:, gap.section], gap.width))
            model.limits = np.maximum(model.limits, scores.max(1))
        return model

    @torch.no_grad()
    def score(self, trace):
        return self.net(inputs(torch.tensor(trace[None])).clamp_max(3))[0].numpy()

    def predict(self, mask, frame, shape):
        section = self.gap.section
        width = self.gap.width
        trace = profile(mask[:, section], width)
        scores = self.score(trace)
        regions = []
        for i, score in enumerate(scores):
            bad = binary_propagation(score > self.limits[i], mask=score > 0)
            if i:
                bad &= trace[0] >= 0.5
            good = ~bad & (trace[0] >= 0.5)
            if not bad.any() or not good.any():
                regions.append(None)
                continue
            x = np.arange(len(bad))
            center = trace[1] if i else np.interp(x, x[good], trace[1, good])
            radius = np.maximum(1, trace[0]) if i else 1
            region = np.zeros_like(mask)
            region[:, section] = bad & (
                abs(np.arange(len(mask))[:, None] / width - center) <= radius / 2
            )
            regions.append(frame.project(shape, region))
        return regions
