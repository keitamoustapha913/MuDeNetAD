"""Recognize two-way mixing between materials learned from healthy views."""

from dataclasses import dataclass
from itertools import permutations

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_material_codes import encode, patches


def pair_features(probabilities, parts, pairs):
    """Own and partner material probabilities on each side, in both orders."""
    codes = [code for _, code in parts]
    mass = np.stack([probabilities[:, mask].mean(1)[:, codes] for mask, _ in parts], 1)
    a, b = pairs.T
    return np.stack([mass[:, a, a], mass[:, a, b], mass[:, b, b], mass[:, b, a]], 2)


def simulate(v):
    """Contrast substantial partial exchanges with one-sided or missing material."""
    fraction = torch.rand((len(v), 2, 1))
    active = torch.rand(fraction.shape) < 0.6
    fraction = fraction * active
    label = active.all(1) & (fraction.max(1).values < 0.92) & (fraction.sum(1) > 0.45)
    mixed = v * (1 - fraction) + v.flip((1, 2)) * fraction
    empty = torch.rand((len(v), 2, 1)) < 0.15
    mixed = mixed * torch.where(empty, torch.rand_like(fraction) * 0.6, 1.0)
    return mixed.flatten(1), (label & ~empty.any(1)).float()


def fit(features, seed):
    data = torch.from_numpy(features.reshape(-1, 4))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.025)
        for _ in range(650):
            batch = data[torch.randint(len(data), (1024,))].view(-1, 2, 2)
            x, y = simulate(batch)
            loss = nn.functional.binary_cross_entropy_with_logits(net(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return net.eval()


@dataclass
class Exchange:
    pairs: np.ndarray
    net: nn.Module

    @classmethod
    def learn(cls, materials, train, seed):
        parts = materials.parts
        pairs = np.array(
            [
                (a, b)
                for a, b in permutations(range(len(parts)), 2)
                if parts[a][1] != parts[b][1]
            ]
        )
        if not len(pairs):
            return None
        sample = np.stack([patches(im) for im in train[::6]])
        features = pair_features(encode(materials.model, sample), parts, pairs)
        return cls(pairs, fit(features, seed))

    @torch.no_grad()
    def predict(self, materials, image, prior):
        probabilities = encode(materials.model, patches(image)[None])
        x = pair_features(probabilities, materials.parts, self.pairs)[0]
        flags = self.net(torch.from_numpy(x)).flatten().numpy() > 0
        if not flags.any():
            return prior
        indices = np.unique(self.pairs[flags])
        mask = np.logical_or.reduce([materials.parts[i][0] for i in indices])
        return (
            cv.resize(
                mask.astype("B"), image.shape[1::-1], interpolation=cv.INTER_NEAREST
            )
            > 0
        )


def complete_regions(materials, pairs, probabilities, prior):
    """Fill scattered predictions only when the partner material is widespread."""
    masses = pair_features(probabilities[None], materials.parts, pairs)[0]
    out = prior.copy()
    for (i, j), (_, transferred, retained, _) in zip(pairs, masses, strict=True):
        if transferred <= 0.5 or retained <= 0.5:
            continue
        mask, _ = materials.parts[i]
        other, code = materials.parts[j]
        region = (
            cv.resize(
                mask.astype("B"), prior.shape[::-1], interpolation=cv.INTER_NEAREST
            )
            > 0
        )
        if (prior & region).sum() < 0.5 * region.sum():
            continue
        nearby = cv.blur(probabilities[:, :, code], (7, 7))
        if (nearby[mask] > 0.15).mean() < 0.8:
            continue
        out |= region
        # The source may have stayed normal during a one-way substitution.
        if 1 - retained > materials.disagreement[j]:
            out |= (
                cv.resize(
                    other.astype("B"), prior.shape[::-1], interpolation=cv.INTER_NEAREST
                )
                > 0
            )
    return out


def spread_warning(inventory, image, prior):
    if not prior.any() or inventory.exchange is None:
        return prior
    materials = inventory.materials
    probability = encode(materials.model, patches(image)[None])[0]
    return complete_regions(materials, inventory.exchange.pairs, probability, prior)
