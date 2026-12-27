"""Predict whether a gap has a bent side and how far the bend reaches."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .mobile_sector import probabilities, project
from .site_notch import Notch, candidates, contrast

SEEDS = (42, 7, 13, 31, 17, 23, 37, 53)


def simulate(x, n, low=6, high=11):
    """Walk away from a simulated gap in either direction, with edge jitter."""
    index = torch.randint(128, (n, 1)) + torch.arange(32) * torch.randint(
        0, 2, (n, 1)
    ).mul(2).sub(1)
    a = x[torch.randint(len(x), (n, 1)), index % 128]
    offset = torch.arange(32)[None, :] - torch.randint(-2, 3, (n, 1))
    length = torch.rand(n, 1) * 48 + 8
    amp = torch.rand(n, 1) * (high - low) + low
    amp[::2] = 0
    shift = amp * (1 - offset.clip(0) / length).clip(0, 1)
    r = (torch.arange(18) + shift[..., None]).clip(0, 17)
    alpha = r - r.floor()
    b = a.gather(2, r.long()) * (1 - alpha) + a.gather(2, r.ceil().long()) * alpha
    bg = a[:, :, :2].mean(2, keepdim=True) + 0.08 * torch.randn(n, 1, 1)
    b = torch.where(offset[..., None] < 0, bg, b)
    return b, amp, shift


def fit_flex(z, seed, steps=300):
    torch.manual_seed(seed)
    x = torch.from_numpy(z.reshape(-1, 128, 18)) / 128 - 1
    net = nn.Sequential(
        nn.Flatten(), nn.Linear(8 * 18, 64), nn.SiLU(), nn.Linear(64, 1)
    )
    extent = nn.Sequential(
        nn.Flatten(), nn.Linear(32 * 18, 64), nn.SiLU(), nn.Linear(64, 32)
    )
    opt = torch.optim.AdamW([*net.parameters(), *extent.parameters()], lr=0.003)
    for _ in range(steps):
        b, amp, shift = simulate(x, 64)
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(b[:, :8]), (amp > 0).float()
        ) + nn.functional.binary_cross_entropy_with_logits(
            extent(b[1::2]), (shift[1::2] > 1).float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), extent.eval()


@torch.no_grad()
def extend_flex(net, z, gap, mode="both"):
    out = gap.copy()
    for sign in (-1, 1):
        starts = np.flatnonzero(~gap & np.roll(gap, sign))
        if not len(starts):
            continue
        idx = (starts[:, None] + sign * np.arange(32)) % 128
        a = torch.from_numpy(z[idx]) / 128 - 1
        side, extent = net[0](a[:, :8]), net[1](a)
        y = {
            "both": torch.minimum(side, extent),
            "extent": extent,
            "side": side.expand_as(extent),
        }[mode].numpy()
        out[idx[y > 0]] = True
    return out


@dataclass
class Flex:
    detector: Notch
    nets: dict

    @classmethod
    def learn(cls, train, val):
        detector = Notch.learn(train, val)
        if detector is None:
            return None
        model = detector.model
        z = np.stack([model.observe(im)[1][: model.count] for im in train])
        with torch.random.fork_rng(devices=[]):
            nets = {s: fit_flex(z, s) for s in SEEDS}
        return cls(detector, nets)

    def options(self, im):
        model = self.detector.model
        pts, z = model.observe(im)
        z = z[: model.count]
        selected = candidates(contrast(z), self.detector.limits)["vote"]
        if not selected.any():
            return
        lo, hi = model.bounds
        pad = (hi - lo) / 2
        for s, net in self.detector.nets.items():
            gaps = probabilities(net, z) > 0.5
            for mode in ("extent", "side", "both", "repeat", "third", "fourth"):
                offset = {"repeat": 2, "third": 4, "fourth": 6}.get(mode, 0)
                head = self.nets[SEEDS[offset + int(s == "7")]]
                mask = np.zeros(im.shape[:2], bool)
                for i in np.flatnonzero(selected):
                    angles = extend_flex(
                        head, z[i], gaps[i], "both" if offset else mode
                    )
                    mask |= project(mask.shape, pts[i], angles, (lo - pad, hi + pad))
                if mask.any():
                    yield s, mode, mask

    def refine(self, im, old, seed):
        if old.any():
            return old
        return next(
            (m for s, t, m in self.options(im) if s == str(seed) and t == "both"), old
        )
