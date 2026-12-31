"""Learn whether a candidate's color fits its site and surrounding normal patches."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def reduce_image(im):
    return cv.resize(im, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA)


def neighborhood(bank, index, y, x, offsets):
    _, h, w, _ = bank.shape
    return (
        bank[
            index[:, None],
            (y[:, None] + offsets[:, 0]).clamp(0, h - 1),
            (x[:, None] + offsets[:, 1]).clamp(0, w - 1),
        ].float()
        / 255
    )


class PatchContext:
    def __init__(self, bank, seed, context=True, steps=800):
        data = torch.as_tensor(bank)
        n, h, w, _ = data.shape
        self.mean = data.float().mean(0) / 255
        self.std = data.float().std(0, unbiased=False) / 255
        self.offsets = torch.tensor(
            [(0, 0)]
            + [
                (r * y, r * x)
                for r in (2, 5, 10)
                for y in range(-1, 2)
                for x in range(-1, 2)
                if x or y
            ]
        )
        self.context = context
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.net = nn.Sequential(
                nn.Linear(6 + 3 * len(self.offsets), 96),
                nn.SiLU(),
                nn.Linear(96, 48),
                nn.SiLU(),
                nn.Linear(48, 1),
            )
            opt = torch.optim.AdamW(self.net.parameters(), lr=0.003)
            batch = 512
            radius = self.offsets.abs().amax(1)
            for _ in range(steps):
                i = torch.randint(n, (batch,))
                y = torch.randint(h, (batch,))
                x = torch.randint(w, (batch,))
                real = neighborhood(data, i, y, x, self.offsets)
                fake = real.roll(1, 0)
                # Half of the negatives keep the original texture but alter the color.
                shift = (
                    torch.randn(batch // 2, 1, 3) * 0.17
                    + torch.randn(batch // 2, 1, 1) * 0.15
                )
                fake[::2] = (real[::2] + shift).clamp(0, 1)
                inside = radius[None, :] < torch.randint(1, 11, (batch, 1))
                mixed = torch.where(inside[:, :, None], fake, real)
                loss = (
                    F.softplus(self.logit(real, y, x)).mean()
                    + F.softplus(-self.logit(mixed, y, x)).mean()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()

    def logit(self, patch, y, x):
        center = patch[:, :1]
        delta = patch[:, 1:] - center
        if not self.context:
            delta = torch.zeros_like(delta)
        features = torch.cat(
            [
                center[:, 0] - 0.5,
                center[:, 0] - self.mean[y, x],
                self.std[y, x],
                delta.flatten(1),
            ],
            1,
        )
        return self.net(features * 5).flatten()

    @torch.no_grad()
    def score(self, image, peak):
        y, x = (torch.tensor([int(a)]) for a in peak)
        patch = neighborhood(
            torch.as_tensor(image)[None],
            torch.zeros(1, dtype=torch.long),
            y,
            x,
            self.offsets,
        )
        return self.logit(patch, y, x).item()


def validation_peaks(fields):
    nearby = np.stack([cv.dilate(z, np.ones((5, 5), "uint8")) for z in fields])
    second, first = np.partition(nearby, -2, axis=0)[-2:]
    ratios = fields / (20 + np.where(nearby == first, second, first))
    return [np.unravel_index(r.argmax(), r.shape) for r in ratios]


def prefer_candidate(base_area, proposal_area, verified):
    """Only revisit an existing alarm when a verified proposal covers more area."""
    return verified and 0 < base_area < proposal_area


class ContextReview:
    """Optional second opinion for existing masks, fitted on healthy images."""

    def __init__(self, train, valid, quantile=0.95):
        from local_outline import LocalOutline

        self.detector = LocalOutline(train, valid)
        bank = np.stack([reduce_image(im) for im in train])
        fields = np.stack([self.detector.field(im) for im in valid])
        calibration = [
            (reduce_image(im), p)
            for im, p in zip(valid, validation_peaks(fields), strict=True)
        ]
        self.models = []
        for seed in [42, 7]:
            net = PatchContext(bank, seed)
            cutoff = np.quantile([net.score(*item) for item in calibration], quantile)
            self.models.append((net, cutoff))

    def review(self, image, base):
        from local_outline import outline

        if base.shape != image.shape[:2] or base.dtype != np.bool_:
            raise ValueError("Expected a binary mask on the image grid")
        if not base.any():
            return base
        field = self.detector.field(image)
        scale = self.detector.scale
        proposal = outline(field, scale, self.detector.limit, base.shape)
        peak = np.unravel_index((field / scale).argmax(), field.shape)
        reduced = reduce_image(image)
        verified = all(net.score(reduced, peak) > limit for net, limit in self.models)
        return (
            proposal if prefer_candidate(base.sum(), proposal.sum(), verified) else base
        )
