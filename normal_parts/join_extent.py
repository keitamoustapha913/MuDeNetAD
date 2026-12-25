"""Learn both edges of an interruption from signed shifts in normal profiles."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .material_span import describe
from .span_profile import profile
from .span_step import features as inputs


def simulate(samples, n=64, *, brief=True, margin=1):
    """Simulate overlapping ends, lasting shifts, short excursions, gaps and intact spans."""
    x = samples[torch.randint(len(samples), (n,))].clone()
    length = x.shape[-1]
    column = torch.arange(length)[None]
    start = torch.randint(8, length - 24, (n, 1))
    shift = torch.randn(n, 1).sign() * (0.35 + torch.rand(n, 1) * 1.05)
    event = torch.randint(6, (n, 1))
    width = torch.randint(2, 20, (n, 1)) * (event == 0)
    end = start + width
    overlap = (column >= start) & (column < end)
    after = column >= end
    center = x[:, 1].clone()
    x[:, 1] += shift * (after.float() + overlap.float() * 0.5) * (event < 3)
    x[:, 0] += overlap * shift.abs().clamp_max(1)
    # Transient changes and gaps.
    temporary = (column >= start) & (
        column < start + torch.randint(1, 5 if brief else 18, (n, 1))
    )
    x[:, 1] += shift * temporary * (event == 3)
    x[:, 0] = torch.where(
        (event == 4) & temporary, torch.rand_like(center) * 0.4, x[:, 0]
    )
    # An offset with no overlap needs support on both sides of the cut.
    # An overlap already supplies a visible interval between the two ends.
    padding = torch.where(width == 0, 2, margin)
    target = (event < 3) & (column >= start - padding) & (column < end + padding)
    lo = center + shift.clamp_max(0) - x[:, 1] - 0.5
    hi = center + shift.clamp_min(0) - x[:, 1] + 0.5
    return inputs(x), target, torch.stack([lo, hi], 1)


def fit(samples, seed, *, brief=True, margin=1):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv1d(3, 16, 5, padding=2),
        nn.SiLU(),
        nn.Conv1d(16, 16, 5, padding=2),
        nn.SiLU(),
        nn.Conv1d(16, 16, 5, dilation=2, padding=4),
        nn.SiLU(),
        nn.Conv1d(16, 3, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.007)
    for _ in range(600):
        x, target, bounds = simulate(samples, brief=brief, margin=margin)
        y = net(x)
        loss = (
            F.binary_cross_entropy_with_logits(y[:, 0], target.float())
            + ((y[:, 1:] - bounds).abs() * target[:, None]).mean() * 4
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def eligible(before, candidate):
    """Refine only a larger proposal covering most of an existing alarm."""
    return (
        before.any()
        and candidate.sum() > before.sum()
        and (before & candidate).sum() * 2 > before.sum()
    )


@dataclass
class JoinExtent:
    gap: object
    net: nn.Module

    @classmethod
    def learn(cls, gap, seed, *, brief=True, margin=1):
        if gap is None or gap.section.stop - gap.section.start <= 32:
            return None
        samples = np.stack(
            [profile(m[:, gap.section], gap.width) for m in gap.span.samples]
        )
        with torch.random.fork_rng(devices=[]):
            return cls(
                gap, fit(torch.tensor(samples), seed, brief=brief, margin=margin)
            )

    @torch.no_grad()
    def predict(self, image, row):
        g = self.gap
        frame, m = g.sample(image, row)
        d, w = describe(m, g.span.bounds)
        if (
            not g.span.width[0] <= w <= g.span.width[1]
            or g.span.model.error(d[:2]) > g.span.limit
        ):
            return {}
        t = profile(m[:, g.section], g.width)
        if t[0].min() < 0.5:
            return {}
        z, lo, hi = self.net(inputs(torch.tensor(t[None])))[0].numpy()
        if z.max() <= 0:
            return {}
        radius = np.maximum(t[0], 1) / 2
        y = np.arange(len(m))[:, None] / g.width - t[1]
        out = {}
        for name, a, b in [("observed", -radius, radius), ("learned", lo, hi)]:
            region = np.zeros_like(m)
            region[:, g.section] = (z > 0) & (y >= a) & (y <= b)
            out[name] = frame.project(image.shape[:2], region)
        return out


@dataclass
class JoinDetector:
    prior: object
    detector: object = None
    model: JoinExtent | None = None

    @classmethod
    def extend(cls, prior, seed):
        from .component_context import ComponentContext

        stage = prior
        while not isinstance(stage, ComponentContext):
            stage = stage.prior
        scan = stage.logical
        if scan.route != "linked":
            return cls(prior)
        return cls(prior, scan.detector, JoinExtent.learn(scan.base.continuity, seed))

    @classmethod
    def learn(cls, train, val, seed=42):
        from .spot_context import SpotDetector

        return cls.extend(SpotDetector.learn(train, val, seed), seed)

    def refinements(self, image, before):
        if self.model is None or not before.any():
            return {}
        row = np.column_stack(self.detector.locate(image))
        return {
            k: v
            for k, v in self.model.predict(image, row).items()
            if eligible(before, v)
        }

    def predict(self, image):
        before = self.prior.predict(image)
        return self.refinements(image, before).get("learned", before)
