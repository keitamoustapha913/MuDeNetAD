"""Preserve local detail while predicting displaced extensions."""

import torch
from torch import nn
from torch.nn import functional as F


class Arc(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Conv2d(4, 12, 5, 2, 2), nn.SiLU())
        self.context = nn.Sequential(
            nn.Conv2d(12, 16, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(16, 24, 3, 1, 1),
            nn.SiLU(),
            nn.Conv2d(24, 16, 3, 1, 1),
            nn.SiLU(),
        )
        self.outline = nn.Sequential(
            nn.Conv2d(28, 12, 3, 1, 1), nn.SiLU(), nn.Conv2d(12, 1, 1)
        )
        self.alarm = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        detail = self.local(x)
        ctx = self.context(detail)
        high = F.interpolate(
            ctx, size=detail.shape[-2:], mode="bilinear", align_corners=False
        )
        mask = self.outline(torch.cat((detail, high), 1))
        return torch.cat(
            (mask, self.alarm(ctx).mean((2, 3), keepdim=True).expand_as(mask)), 1
        )


def overlap(logits, target):
    prob = logits.sigmoid()
    hit = (prob * target).sum((1, 2))
    return (1 - (2 * hit + 1) / ((prob + target).sum((1, 2)) + 1)).mean()


def confirmed(old, area, sizes):
    return min(sizes) > 0 and (old > 0 or min(sizes) > area / 4)


def inspect(train, val, photos, prior, seed):
    """Refine the surface stage before applying the fracture check."""
    from .site_bend import examples, fit, geometry, proposals
    from .site_tip import evidence, learn

    tray = learn(train, val)
    model = geometry(train, len(tray[2])) if tray is not None else None
    if model is None:
        yield from prior
        return
    sets = examples(train, model)
    nets = {short: fit(sets, seed, shorten=short, fine=True) for short in (False, True)}
    limits = {}
    for im in val:
        for key, (score, _) in proposals(im, model, nets).items():
            limits[key] = max(score, limits.get(key, -float("inf")))
    for im, old in zip(photos, prior, strict=True):
        opts = proposals(im, model, nets)
        if all(k in limits and k in opts and opts[k][0] > limits[k] for k in nets):
            masks = [opts[k][1] > 0.5 for k in nets]
            if (
                confirmed(old.sum(), tray[-1], [m.sum() for m in masks])
                and evidence(tray, im) is not None
            ):
                yield masks[0]
                continue
        yield old
