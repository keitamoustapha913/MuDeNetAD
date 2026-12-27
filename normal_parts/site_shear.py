"""Learn which side of a short gap is displaced from the normal rim."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .mobile_sector import probabilities, project
from .site_notch import Notch, candidates, contrast


def train_shear(z, seed, steps=400):
    torch.manual_seed(seed)
    x = torch.tensor(z.reshape(-1, 128, 18)).transpose(1, 2) / 128 - 1
    layers = []
    for i, j, d in [(18, 24, 1), (24, 24, 2), (24, 16, 4), (16, 16, 8), (16, 16, 4)]:
        layers.extend(
            [
                nn.Conv1d(i, j, 3, padding=d, dilation=d, padding_mode="circular"),
                nn.SiLU(),
            ]
        )
    net = nn.Sequential(*layers, nn.Conv1d(16, 1, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        a = x[torch.randint(len(x), (32,))]
        pos = torch.randint(128, (32, 1, 1))
        width = torch.rand(32, 1, 1) * 5 + 1
        width[::3] = 0
        offset = (torch.arange(128) - pos + 64) % 128 - 64
        dist = offset.abs()
        bg = (
            a[:, :2].mean(1, keepdim=True).clip(-1, -0.2) + torch.randn(32, 1, 1) * 0.08
        )
        mix = (width - dist + 0.5).clip(0, 1) * (width > 0)
        length = 16 + torch.rand(32, 1, 1) * 48
        amp = torch.rand(32, 1, 1) * 8 + 3
        amp[::2] = 0
        side = offset * torch.randint(0, 2, (32, 1, 1)).mul(2).sub(1)
        shift = amp * (1 - dist / length).clip(0, 1) * (side > 0) * (width > 0)
        target = (shift > 1).float()
        index = (torch.arange(18)[None, :, None] + shift).clip(0, 17)
        alpha = index - index.floor()
        a = (
            a.gather(1, index.long()) * (1 - alpha)
            + a.gather(1, index.ceil().long()) * alpha
        )
        b = a * (1 - mix) + (bg + torch.randn_like(a) * 0.035) * mix
        b = nn.functional.avg_pool1d(
            nn.functional.pad(b, (1, 1), mode="circular"), 3, 1
        )
        loss = nn.functional.binary_cross_entropy_with_logits(net(b), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def connected(gap, extra):
    """Grow only from an existing gap, including across angle zero."""
    mask = gap.copy()
    for _ in range(len(mask)):
        more = mask | ((np.roll(mask, 1) | np.roll(mask, -1)) & extra)
        if np.array_equal(mask, more):
            break
        mask = more
    return mask


def intrusion(z, gaps, peak):
    """Does the inward end of a flagged ray reach ordinary rim brightness?"""
    return ((z[:, :, 0] >= peak) & gaps).any(axis=1, keepdims=True)


@dataclass
class Shear:
    detector: Notch
    nets: dict
    peak: float

    @classmethod
    def learn(cls, train, val):
        detector = Notch.learn(train, val)
        if detector is None:
            return None
        model = detector.model
        z = np.stack([model.observe(im)[1][: model.count] for im in train])
        with torch.random.fork_rng(devices=[]):
            nets = {s: train_shear(z, s) for s in (42, 7, 13, 31)}
        return cls(detector, nets, float(np.median(z, axis=(0, 1, 2)).max()))

    def options(self, im):
        model = self.detector.model
        pts, z = model.observe(im)
        z = z[: model.count]
        selected = candidates(contrast(z), self.detector.limits)["vote"]
        if not selected.any():
            return
        lo, hi = model.bounds
        pad = (hi - lo) / 2
        bends = {s: probabilities(net, z) > 0.5 for s, net in self.nets.items()}
        for s, net in self.detector.nets.items():
            gaps = probabilities(net, z) > 0.5
            inside = intrusion(z, gaps, self.peak)
            for tag, extra in [
                ("base", np.zeros_like(gaps)),
                ("single", bends[int(s)]),
                ("pair", bends[42] & bends[7]),
                ("repeat", bends[13] & bends[31]),
                ("confirmed", bends[int(s)] & inside),
                ("independent", bends[13 if s == "42" else 31] & inside),
            ]:
                mask = np.zeros(im.shape[:2], bool)
                for i in np.flatnonzero(selected):
                    mask |= project(
                        mask.shape,
                        pts[i],
                        connected(gaps[i], extra[i]),
                        (lo - pad, hi + pad),
                    )
                if mask.any():
                    yield s, tag, mask

    def refine(self, im, old, seed):
        if old.any():
            return old
        return next(
            (m for s, t, m in self.options(im) if s == str(seed) and t == "confirmed"),
            old,
        )
