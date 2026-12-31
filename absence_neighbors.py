"""Learn local evidence of surviving material from connected synthetic removals."""

import numpy as np
import torch
from torch import nn

from material_absence import (
    AbsenceLogit,
    MaterialAbsence,
    chroma,
    connected_samples,
    regions,
    spatial_summary,
    thumbnail,
)


def neighborhoods(values, region):
    # Sort within the neighborhood so rotations and flips share all weights.
    y, x = np.where(region)
    grid = np.zeros((len(values), region.shape[0] + 2, region.shape[1] + 2), "f")
    grid[:, y + 1, x + 1] = values
    patches = np.stack(
        [grid[:, y + i, x + j] for i in range(3) for j in range(3)], axis=-1
    )
    return torch.from_numpy(np.sort(patches, axis=-1))


def features(values, region):
    patches = neighborhoods(values, region)
    # Pool each order statistic spatially, retaining evidence from small remnants.
    sparse = torch.cat(
        [
            patches.topk(max(1, round(patches.shape[1] * fraction)), dim=1).values.mean(
                1
            )
            for fraction in (0.01, 0.1)
        ],
        dim=1,
    )
    return torch.cat([sparse, torch.from_numpy(spatial_summary(values, region))], dim=1)


@torch.random.fork_rng(devices=[])
def fit_neighbor(fields, region, background, seed, *, local=True):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    material = fields[:, region]
    bg = fields[:, background]
    empty = np.take_along_axis(
        bg, rng.integers(bg.shape[1], size=material.shape), axis=1
    )
    occupied = connected_samples(rng, region, material, empty)

    def encode(values):
        if local:
            return features(values, region)
        return torch.from_numpy(spatial_summary(values, region))

    data = encode(np.concatenate([empty, occupied]))
    center = data.mean(0)
    scale = data.std(0).clamp_min(1e-5)
    data = (data - center) / scale
    target = (torch.arange(len(data)) < len(fields)).float()
    net = AbsenceLogit(data.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.05)
    for _ in range(240):
        idx = torch.randint(len(data), (64,))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(data[idx]), target[idx]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def score(samples):
        return net((encode(samples[:, region]) - center) / scale).numpy()

    return score


class NeighborReview(MaterialAbsence):
    @classmethod
    def fit(cls, train, valid, seed, *, local=True, full_background=True):
        fields = np.stack([chroma(thumbnail(im)) for im in train])
        held = np.stack([chroma(thumbnail(im)) for im in valid])
        pairs = list(regions(fields))
        masks = [m for m, _ in pairs]
        if not masks:
            return cls([])
        background = ~np.logical_or.reduce(masks)
        parts = []
        for mask, base in pairs:
            score = fit_neighbor(
                fields, mask, background if full_background else base, seed, local=local
            )
            if score(held).max() < 0 and score(fields).max() < 0:
                parts.append((mask, score))
        return cls(parts)
