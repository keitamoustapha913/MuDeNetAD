"""Estimate local material damage by denoising healthy patch descriptors."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_material_codes import patches


def fit(x, seed, steps=400):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        d = x.shape[1]
        net = nn.Sequential(
            nn.Linear(d, 48), nn.Tanh(), nn.Linear(48, 48), nn.Tanh(), nn.Linear(48, d)
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.005)
        for _ in range(steps):
            batch = x[torch.randint(len(x), (512,))]
            noisy = batch + torch.randn_like(batch) * 0.6
            loss = (net(noisy) - batch).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return net.eval()


@dataclass
class MaterialRepair:
    mask: np.ndarray
    mean: np.ndarray
    transform: np.ndarray
    net: nn.Module
    limits: np.ndarray
    baseline: np.ndarray | None = None
    peaks: np.ndarray | None = None

    @classmethod
    def learn(cls, mask, training, validation, seed):
        data = training[:, mask].reshape(-1, training.shape[-1])
        center = data.mean(0)
        values, vectors = np.linalg.eigh(np.cov(data.T))
        transform = (
            vectors / np.sqrt(values.clip(0) + max(values.max() * 1e-4, 1e-12))
        ).astype("f")
        x = torch.from_numpy((data - center) @ transform)
        model = cls(mask, center, transform, fit(x, seed), np.ones(2))
        model.limits = model.errors(validation).max(axis=(1, 2)).clip(1e-6)
        model.baseline = np.quantile(model.scores(validation), 0.95, axis=1)
        model.peaks = model.excess(validation).max(axis=(1, 2, 3)).clip(1e-6)
        return model

    @torch.no_grad()
    def errors(self, features):
        x = torch.from_numpy((features[:, self.mask] - self.mean) @ self.transform)
        return torch.stack([x.norm(dim=-1), (x - self.net(x)).norm(dim=-1)]).numpy()

    def scores(self, features):
        return self.errors(features) / self.limits[:, None, None]

    def excess(self, features):
        scores = self.scores(features)
        out = np.zeros((*scores.shape[:2], *self.mask.shape), "f")
        out[:, :, self.mask] = np.maximum(scores - self.baseline[:, None, :], 0)
        for grid in out.reshape(-1, *self.mask.shape):
            cv.blur(grid, (5, 5), dst=grid)
        return out

    def maps(self, features):
        raw, repair = self.excess(features) / self.peaks[:, None, None, None]
        return raw, repair, np.maximum(raw, repair)


METHODS = ("integrated", "distance", "repair", "joint_repair")


def refine(prior, result, support, score):
    """Preserve partial inventory masks and widespread material substitutions."""
    high = score.max()
    if high <= 1.5:
        return result
    if prior.any() and not np.array_equal(prior, support):
        return result
    cut = max(0.45, 0.18 * high)
    if (score > cut).sum() > 0.3 * score.size * support.mean():
        return result
    local = cv.resize(score, prior.shape[::-1]) > cut
    return (result & ~support) | local


def features(images):
    return np.stack([patches(im)[:, :, :6] for im in images])


def predict(parts, training, validation, test, priors, seed):
    results = {name: list(priors) for name in METHODS[1:]}
    for mask, _ in parts:
        model = MaterialRepair.learn(mask, training, validation, seed)
        support = (
            cv.resize(
                mask.astype("B"), priors[0].shape[::-1], interpolation=cv.INTER_NEAREST
            )
            > 0
        )
        for name, maps in zip(results, model.maps(test), strict=True):
            for i, (prior, score) in enumerate(zip(priors, maps, strict=True)):
                results[name][i] = refine(prior, results[name][i], support, score)
    return results


def evaluate(model, train, val, test, priors, seed, records, truth):
    predictions = predict(
        model.materials.parts,
        features(train),
        features(val),
        features(test),
        priors,
        seed,
    )
    return {
        name: [
            (good, logical, p.sum(), area, (p & t).sum())
            for (good, logical, _, area, _), p, t in zip(
                records, masks, truth, strict=True
            )
        ]
        for name, masks in predictions.items()
    }


def extend(previous, regional):
    return {
        seed: {
            "integrated": rows["integrated"],
            **regional.get(seed, dict.fromkeys(METHODS[1:], rows["integrated"])),
        }
        for seed, rows in previous.items()
    }
