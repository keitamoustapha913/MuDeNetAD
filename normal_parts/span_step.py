"""Learn persistent offsets from signed increments of a normal material trace."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .span_profile import profile


def features(trace, signed=True):
    width, center = trace.unbind(1)
    delta = torch.diff(center, dim=1)
    if not signed:
        delta = delta.abs()
    return torch.stack(
        [width, nn.functional.pad(delta, (1, 0)), nn.functional.pad(delta, (0, 1))], 1
    ).clamp(-3, 3)


def perturb(samples, count=64):
    x = samples[torch.randint(len(samples), (count,))].clone()
    n = x.shape[-1]
    col = torch.arange(n)[None]
    start = torch.randint(5, n - 5, (count, 1))
    size = torch.rand(count, 1) * 0.8 + 0.2
    shift = torch.randn(count, 1).sign() * size
    kind = torch.randint(4, (count, 1))
    after = col >= start
    interval = after & (col < start + torch.randint(1, 5, (count, 1)))
    x[:, 1] += shift * ((after & (kind < 2)) | (interval & (kind == 2)))
    target = (kind < 2) & ((col - start).abs() <= 1)
    return x, target.float()


def fit(samples, seed, signed=True):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv1d(3, 16, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(16, 16, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(16, 1, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.008)
        for _ in range(500):
            x, y = perturb(samples)
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(features(x, signed))[:, 0], y
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@dataclass
class Step:
    gap: object
    net: nn.Module
    signed: bool
    limit: float
    held: float = 0.0

    @classmethod
    def learn(cls, gap, val, rows, seed, signed=True):
        if gap is None or gap.section.stop - gap.section.start <= 10:
            return None
        train = torch.tensor(
            np.stack([profile(m[:, gap.section], gap.width) for m in gap.span.samples])
        )
        model = cls(gap, fit(train, seed, signed), signed, 0.0)
        model.limit = max(
            0.0,
            max(
                float(model.score(model.trace(gap.sample(im, row)[1])).max())
                for im, row in zip(val, rows["val"], strict=True)
            ),
        )
        model.held = model.limit
        with torch.no_grad():
            model.limit = max(
                model.limit, float(model.net(features(train, signed)).max())
            )
        return model

    def trace(self, mask):
        return profile(mask[:, self.gap.section], self.gap.width)

    @torch.no_grad()
    def score(self, trace):
        return self.net(features(torch.tensor(trace[None]), self.signed))[0, 0].numpy()

    def predict(self, image, row, *, held=False):
        frame, m = self.gap.sample(image, row)
        p = self.trace(m)
        score = self.score(p)
        selected = score > (self.held if held else self.limit)
        if not selected.any():
            return None
        region = np.zeros_like(m)
        region[:, self.gap.section] = selected & (
            abs(np.arange(len(m))[:, None] / self.gap.width - p[1]) <= 0.5
        )
        return frame.project(image.shape[:2], region)


@dataclass
class StepContext:
    prior: object
    detector: object = None
    step: Step | None = None

    @classmethod
    def learn(cls, train, val, seed=42):
        from .attachment_rank import AttachmentContext
        from .component_context import ComponentContext

        prior = AttachmentContext.learn(train, val, seed)
        stage = prior
        while not isinstance(stage, ComponentContext):
            stage = stage.prior
        scan = stage.logical
        if scan.route != "linked" or scan.base.continuity is None:
            return cls(prior)
        rows = {
            "val": np.stack([np.column_stack(scan.detector.locate(im)) for im in val])
        }
        return cls(
            prior, scan.detector, Step.learn(scan.base.continuity, val, rows, seed)
        )

    def predict(self, image):
        before = self.prior.predict(image)
        if self.step is None or before.any():
            return before
        candidate = self.step.predict(
            image, np.column_stack(self.detector.locate(image))
        )
        return before if candidate is None else candidate
