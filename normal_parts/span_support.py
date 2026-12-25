"""Resolve ambiguous median widths using the entire learned material span."""

from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import nn

from .context_absence import complete
from .material_span import describe

KINDS = ("single", "gap", "absent", "multiple")


def traces(gap, masks):
    return torch.as_tensor(
        np.asarray(masks)[:, :, slice(*gap.span.bounds)].sum(1) / gap.width,
        dtype=torch.float32,
    )


def examples(train, n=24):
    def draw():
        return train[torch.randint(len(train), (n,))] * (0.8 + 0.4 * torch.rand(n, 1))

    x = draw()
    noise = torch.rand_like(x) * 0.15
    size = 0.1 + 0.6 * torch.rand(n, 1)
    start = (1 - size) * torch.rand(n, 1)
    u = torch.arange(x.shape[1]) / x.shape[1]
    broken = torch.where((u >= start) & (u < start + size), noise, x)
    return torch.cat([x, broken, noise, x + draw()]), torch.arange(4).repeat_interleave(
        n
    )


def fit(train, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv1d(1, 12, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(12, 12, 5, padding=2),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(12, 4),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.008)
        for _ in range(300):
            x, y = examples(train)
            loss = nn.functional.cross_entropy(net(x[:, None]), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@dataclass
class Support:
    base: object
    net: nn.Module

    @classmethod
    def learn(cls, base, seed):
        if any(
            m is None for m in (base.continuity, base.profile, base.links, base.repairs)
        ):
            return None
        return cls(base, fit(traces(base.continuity, base.span.samples), seed))

    @torch.no_grad()
    def inspect(self, image, row):
        b = self.base
        threshold = b.scan.vacancy.threshold
        if not complete(row[:-1, 2], threshold) or row[-1, 2] >= threshold:
            return None
        frame, m = b.continuity.sample(image, row)
        d, w = describe(m, b.span.bounds)
        lo, hi = b.span.width
        if lo <= w <= hi:
            return None
        kind = KINDS[self.net(traces(b.continuity, [m])[:, None]).argmax().item()]
        candidate = None
        if w < lo and b.span.model.error(d[:2]) <= b.span.limit:
            candidate, _ = b.profile.predict(m, frame, image.shape[:2])
        elif w > hi:
            # Suppress only the width veto for the two attachment estimates.
            span = replace(b.span, width=(w, w))
            a = span.inspect(image, row, threshold)
            c = replace(b.links, span=span).inspect(
                image, row, threshold, repairs=b.repairs, confirm=True
            )
            if a and c and a[0] == c[0] == "position":
                candidate = a[1] | c[1]
        if candidate is None or not candidate.any():
            return None
        return kind, "gap" if w < lo else "single", candidate


@dataclass
class SupportDetector:
    prior: object
    detector: object = None
    support: Support | None = None

    @classmethod
    def learn(cls, train, val, seed=42):
        from .component_context import ComponentContext
        from .inventory_vote import VoteDetector

        prior = VoteDetector.learn(train, val, seed)
        stage = prior
        while not isinstance(stage, ComponentContext):
            stage = stage.prior
        scan = stage.logical
        if scan.route != "linked":
            return cls(prior)
        return cls(prior, scan.detector, Support.learn(scan.base, seed))

    def predict(self, image):
        if self.support is not None:
            result = self.support.inspect(
                image, np.column_stack(self.detector.locate(image))
            )
            if result and result[0] == result[1]:
                return result[2]
        return self.prior.predict(image)
