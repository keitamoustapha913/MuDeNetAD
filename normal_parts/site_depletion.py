"""Detect a missing ingredient by learning the distribution of material patches."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def patches(image, shape):
    colors = cv.cvtColor(image, cv.COLOR_BGR2YCrCb).astype("f")
    y = colors[:, :, 0]
    raw = np.dstack((colors, y * y, abs(y - cv.GaussianBlur(y, (9, 9), 2))))
    values = cv.resize(raw, shape[::-1], interpolation=cv.INTER_AREA)
    values[:, :, 3] = np.sqrt((values[:, :, 3] - values[:, :, 0] ** 2).clip(0))
    return values


def moments(bank):
    return np.hstack((bank.mean(1), bank.std(1)))


def deplete(bank, count=8192):
    """Thin a different direction in appearance space for each synthetic mixture."""
    samples = bank[
        torch.randint(len(bank), (count, 1)), torch.randint(bank.size(1), (count, 192))
    ]
    delta = samples - samples.mean(1, keepdim=True)
    directions = torch.randn(count, 1, bank.size(2))
    rank = ((delta / delta.std(1, keepdim=True).clamp_min(0.01)) * directions).sum(2)
    kept = samples[torch.arange(count)[:, None], rank.topk(128).indices]
    return torch.cat((kept.mean(1), kept.std(1, unbiased=False)), 1).numpy()


def fit(bank, center, transform, normal, seed, steps=100):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        negative = torch.from_numpy(
            (deplete(torch.from_numpy(bank)) - center) @ transform
        )
        positive = torch.from_numpy(normal)
        net = nn.Linear(positive.size(1), 1)
        nn.init.constant_(net.weight, 0.1)
        nn.init.constant_(net.bias, -2.0)
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            good = positive[torch.randint(len(positive), (256,))]
            good = good + torch.randn_like(good) * 0.3
            bad = negative[torch.randint(len(negative), (256,))]
            p, q = net(torch.cat([good, bad]).square()).chunk(2)
            loss = nn.functional.softplus(p).mean() + nn.functional.softplus(-q).mean()
            # Retain the equal-weight distance as a prior for weak evidence.
            loss = loss + 10 * (net.weight - 0.1).square().sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.weight.detach().numpy()[0], net.bias.item()


@dataclass
class Mixture:
    mask: np.ndarray
    center: np.ndarray
    transform: np.ndarray
    weights: np.ndarray
    limit: float

    @classmethod
    def learn(cls, mask, bank, n, seed, mode):
        x = moments(bank)
        center = x[:n].mean(0)
        cov = np.cov(x[:n].T)
        ridge = max(0.1 * np.trace(cov) / len(center), 1e-8)
        transform = np.linalg.inv(
            np.linalg.cholesky(cov + np.eye(len(center)) * ridge)
        ).T.astype("f")
        z = (x - center) @ transform
        if mode == "learned":
            weights, bias = fit(bank[:n], center, transform, z[:n], seed)
        else:
            weights, bias = np.ones_like(center), 0.0
        # Score one image at a time as in inference. Batched reductions can
        # otherwise move the healthy maximum just above its own threshold.
        model = cls(mask, center, transform, weights, -bias)
        model.limit = max(model.limit, max(map(model.score, bank)))
        return model

    def score(self, samples):
        x = moments(np.ascontiguousarray(samples)[None])[0]
        z = (x - self.center) @ self.transform
        return float(z**2 @ self.weights)


@dataclass
class Depletion:
    mixtures: list[Mixture]

    @classmethod
    def learn(cls, parts, train, validation, seed, mode):
        if not parts or len(train) < 2:
            return None
        shape = parts[0][0].shape
        fields = np.stack(
            [patches(im, shape) for images in (train, validation) for im in images]
        )
        models = [
            Mixture.learn(m, fields[:, m], len(train), seed, mode)
            for m, _ in parts
            if m.any()
        ]
        return cls(models) if models else None

    def predict(self, image, prior):
        if prior.any():
            return prior
        field = patches(image, self.mixtures[0].mask.shape)
        scores = [
            model.score(field[model.mask]) - model.limit for model in self.mixtures
        ]
        if max(scores) <= 0:
            return prior
        mask = self.mixtures[np.argmax(scores)].mask
        return (
            cv.resize(
                mask.astype("B"), prior.shape[::-1], interpolation=cv.INTER_NEAREST
            )
            > 0
        )
