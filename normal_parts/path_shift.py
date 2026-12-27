"""Recognize lasting displacements by learning local changes along a material path."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .span_profile import profile
from .strand import corridor


def windows(mask, width):
    # Compare one material width to either side. Preserve the angular sign.
    trace = profile(mask, float(width))
    radius = round(width)
    if trace.shape[1] <= 2 * radius:
        return None
    local = np.lib.stride_tricks.sliding_window_view(trace, 2 * radius + 1, axis=1)
    return torch.tensor(local.transpose(1, 0, 2))


def encode(x):
    widths, centers = x.unbind(1)
    return torch.cat([widths - 1, centers - centers.mean(1, keepdim=True)], 1)


def practice(bank, n=256):
    x = bank[torch.randint(len(bank), (n,))].clone()
    radius = x.shape[-1] // 2
    col = torch.arange(-radius, radius + 1)[None]
    offset = torch.randint(-radius, radius + 1, (n, 1))
    shift = torch.randn(n, 1).sign() * (0.2 + 0.9 * torch.rand(n, 1))
    kind = torch.randint(5, (n, 1))
    left = x[:, 1, radius : radius + 1].clone()
    transition = torch.rand(n, 1) * 3 + 0.1
    after = ((col - offset) / transition + 0.5).clip(0, 1)
    # A lasting step, a short excursion, a gradual bend or an intact path.
    return_at = offset + torch.randint(1, max(2, radius // 2), (n, 1))
    transient = after * (col < return_at)
    ramp = (col / radius + 1) * 0.5
    x[:, 1] += shift * torch.where(
        kind < 2,
        after,
        torch.where(kind == 2, transient, torch.where(kind == 3, ramp, 0)),
    )
    # Vary evidence at the transition independently of displacement.
    x[:, 0] *= 1 - (col == offset) * torch.rand(n, 1) * 0.55
    target = ((kind < 2) & (offset.abs() <= radius * 0.3)).float()
    center = x[:, 1, radius : radius + 1]
    bounds = torch.cat(
        [
            left + shift.clamp_max(0) - center - 0.5,
            left + shift.clamp_min(0) - center + 0.5,
        ],
        1,
    )
    return x, target, bounds


def fit(bank, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(bank.shape[-1] * 2, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 3),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(900):
            x, t, b = practice(bank)
            z = net(encode(x))
            loss = (
                F.binary_cross_entropy_with_logits(z[:, :1], t)
                + ((z[:, 1:] - b).abs() * t).mean() * 4
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def supported(w, span):
    # The synthetic task shifts the center by at most 1.1 normal widths.
    # A larger excursion can indicate that the trace jumped to another object.
    center = w[span, 1].numpy()
    return bool(len(center) and np.ptp(center) <= 1.1)


def strongest(logits):
    edges = np.diff(np.r_[0, logits > 0, 0])
    start = np.flatnonzero(edges == 1)
    stop = np.flatnonzero(edges == -1)
    return max(
        (
            (float(logits[a:b].sum()), slice(a, b))
            for a, b in zip(start, stop, strict=True)
        ),
        key=lambda item: item[0],
        default=(0.0, slice(0, 0)),
    )


def prepare(images, layout, turn):
    return [
        region[2] for im in images if (region := corridor(im, layout, turn)) is not None
    ]


@dataclass
class PathShift:
    layout: tuple
    turn: int
    width: float
    net: nn.Module
    limit: float

    @classmethod
    def learn(cls, train, val, seed):
        from .island_appearance import discover
        from .linked import supports

        layout = discover(train)
        if layout is None or layout[2] != 2:
            return None
        delta = np.median(
            [
                np.abs(np.diff(supports(im, *layout[:2])[:, :2], axis=0)[0])
                for im in train[:: max(1, len(train) // 24)]
            ],
            axis=0,
        )
        turn = int(delta.argmax())
        masks = prepare(train, layout, turn)
        if len(masks) < 0.9 * len(train):
            return None
        width = float(np.median([np.median(m.sum(0)) for m in masks]))
        if width < 4:
            return None
        bank = [w for m in masks if (w := windows(m, width)) is not None]
        if len(bank) < 0.9 * len(train):
            return None
        model = cls(layout, turn, width, fit(torch.cat(bank), seed), 0.0)
        calibration = bank + [
            w
            for m in prepare(val, layout, turn)
            if (w := windows(m, width)) is not None
        ]
        model.limit = max(strongest(model.score(w)[0])[0] for w in calibration)
        return model

    @torch.no_grad()
    def score(self, w):
        return self.net(encode(w)).numpy().T

    def masks(self, image):
        region = corridor(image, self.layout, self.turn)
        if region is None:
            return {}
        left, _, mask, _ = region
        return self.project(mask, left, np.rot90(image, self.turn).shape[:2])

    def project(self, mask, left, shape):
        w = windows(mask, self.width)
        if w is None:
            return {}
        z, lo, hi = self.score(w)
        mass, span = strongest(z)
        if mass <= self.limit:
            return {}
        radius = round(self.width)
        y = np.arange(len(mask))[:, None] / self.width - w[span, 1, radius].numpy()
        result = {}
        for name, lower, upper in [
            ("learned", lo[span], hi[span]),
            ("center", -0.5, 0.5),
        ]:
            out = np.zeros(shape, bool)
            x = left + radius
            out[:, x + span.start : x + span.stop] = (lower <= y) & (y <= upper)
            projected = np.rot90(out, -self.turn)
            result["raw_" + name] = projected
            if supported(w, span):
                result[name] = projected
        return result

    @property
    def limits(self):
        return {"width": self.width, "mass": self.limit, "turn": self.turn}


@dataclass
class ShiftInspector:
    prior: object
    model: PathShift | None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        from .attachment_extent import AttachmentInspector

        return cls(
            AttachmentInspector.learn(train, val, seed),
            PathShift.learn(train, val, seed),
        )

    def predict(self, image):
        old = self.prior.predict(image)
        if self.model is None or old.any():
            return old
        return self.model.masks(image).get("learned", old)
