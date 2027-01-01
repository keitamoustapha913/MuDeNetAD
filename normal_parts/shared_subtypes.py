"""Learn consistent subgroups of a moving inventory from healthy sets."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_roaming as roaming
from .shared_roles import partition, probs


def profiles(image, centers, size):
    """Sample spokes at native resolution in the detected template's frame."""
    angles = np.arange(64) * np.pi / 32
    directions = np.stack([np.cos(angles), np.sin(angles)], 1)
    radius = np.arange(size + 2) * 0.5
    scale = np.array(image.shape[1::-1]) / np.array(roaming.thumb(image).shape[::-1])
    points = (
        centers[:, None, None, ::-1] + 0.5 + radius[None, :, None, None] * directions
    )
    grid = (points * scale - 0.5).reshape(-1, len(angles), 2).astype("f")

    def sample(im):
        return (
            cv.remap(im, grid, None, cv.INTER_LINEAR)
            .reshape(len(centers), len(radius), len(angles))
            .astype("f")
        )

    rings = sample(cv.cvtColor(image, cv.COLOR_BGR2GRAY)).mean(2)
    rays = (
        cv.remap(image, grid, None, cv.INTER_LINEAR)
        .reshape(len(centers), len(radius), len(angles), 3)
        .astype("f")
    )
    return rings, rays.mean(-1).transpose(0, 2, 1)


@torch.random.fork_rng(devices=[])
def verifier(rays, labels, seed):
    torch.manual_seed(seed)
    x = torch.tensor(rays, dtype=torch.float32) / 255
    model = nn.Sequential(nn.Linear(x.shape[-1], 32), nn.SiLU(), nn.Linear(32, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    target = torch.tensor(labels, dtype=torch.float32)[:, :, None].expand(*x.shape[:-1])
    for _ in range(160):
        loss = nn.functional.binary_cross_entropy_with_logits(
            model(x).squeeze(-1), target
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


@torch.no_grad()
def agreement(model, rays, labels):
    votes = (
        model(torch.tensor(rays, dtype=torch.float32) / 255)
        .squeeze(-1)
        .sigmoid()
        .mean(-1)
        .numpy()
    )
    return np.where(labels == 1, votes, 1 - votes).min(-1)


def distances(features, bank, exclude_self=False):
    a = features.reshape(-1, features.shape[-1])
    d = torch.cdist(torch.from_numpy(a), torch.from_numpy(bank))
    if exclude_self:
        d[: len(bank)].fill_diagonal_(float("inf"))
    return d.min(1).values.numpy().reshape(features.shape[:-1]).max(-1)


def split(features, ntrain, seed, shuffle=False):
    x = features[:ntrain]
    if shuffle:
        x = (
            np.random.default_rng(seed)
            .permutation(x.reshape(-1, x.shape[-1]))
            .reshape(x.shape)
        )
    model = partition(x, 2, seed)
    labels = probs(model, features).argmax(-1)
    totals = labels.sum(1)
    if totals[0] in (0, features.shape[1]) or np.any(totals != totals[0]):
        return None
    return model, labels


@dataclass
class Subtypes:
    moving: roaming.Moving
    classifier: tuple
    expected: int
    check: nn.Module
    bank: np.ndarray
    distance_limit: float
    vote_limit: float
    weakest: float
    extra: float
    shuffled_accepted: bool

    @classmethod
    def learn(cls, moving, train, valid, seed):
        if moving is None or moving.net is None or not len(train) or not len(valid):
            return None
        images = [*train, *valid]
        n = moving.count
        scores, centers = roaming.dense(
            moving.net, list(map(roaming.thumb, images)), moving.template
        )
        if scores.shape[1] <= n:
            return None
        features, rays = map(
            np.stack,
            zip(
                *(
                    profiles(im, c[:n], len(moving.template))
                    for im, c in zip(images, centers, strict=True)
                )
            ),
        )
        result = split(features, len(train), seed)
        if result is None:
            return None
        model, labels = result
        check = verifier(rays[: len(train)], labels[: len(train)], seed)
        bank = features[: len(train)].reshape(-1, features.shape[-1])
        return cls(
            moving,
            model,
            int(labels[0].sum()),
            check,
            bank,
            float(distances(features, bank, True).max()),
            float(np.percentile(agreement(check, rays, labels), 5)),
            float(np.percentile(scores[:, n - 1], 5)),
            float(scores[:, n].max()),
            split(features, len(train), seed, True) is not None,
        )

    def options(self, image):
        n = self.moving.count
        scores, centers = roaming.dense(
            self.moving.net, [roaming.thumb(image)], self.moving.template
        )
        empty = np.zeros(image.shape[:2], bool)
        if (
            scores.shape[1] <= n
            or scores[0, n - 1] < self.moving.floor
            or scores[0, n] > self.extra
        ):
            return empty, empty, empty
        features, rays = profiles(image, centers[0, :n], len(self.moving.template))
        labels = probs(self.classifier, features).argmax(-1)
        if labels.sum() == self.expected:
            return empty, empty, empty
        area = (
            cv.resize(
                self.moving.area, image.shape[1::-1], interpolation=cv.INTER_NEAREST
            )
            > 0
        )
        if (
            scores[0, n - 1] < self.weakest
            or distances(features, self.bank) > self.distance_limit
        ):
            return area, empty, empty
        return (
            area,
            area,
            area if agreement(self.check, rays, labels) >= self.vote_limit else empty,
        )

    def predict(self, image):
        return self.options(image)[-1]


@dataclass
class Inspector:
    base: roaming.AdaptiveInspector
    types: Subtypes | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = roaming.AdaptiveInspector.learn(sources, images, valid, seed)
        return cls(base, Subtypes.learn(base.moving, images, valid, seed))

    def predict(self, image):
        mask = self.base.predict(image)
        return mask if self.types is None else mask | self.types.predict(image)
