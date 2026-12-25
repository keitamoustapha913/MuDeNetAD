"""Estimate where aligned edges normally appear within learned material regions."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .region_lines import bundles, color_model, color_score, segments


def field(freq, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        y = torch.tensor(freq.flatten(), dtype=torch.float32)
        coords = torch.stack(
            torch.meshgrid(
                *[torch.linspace(-1, 1, d) for d in freq.shape], indexing="ij"
            ),
            -1,
        ).reshape(-1, 2)
        phase = coords @ torch.randn(2, 32) * torch.logspace(0, 2, 32)
        x = torch.cat([coords, phase.sin(), phase.cos()], 1)
        net = nn.Sequential(
            nn.Linear(x.shape[1], 64),
            nn.SiLU(),
            nn.Linear(64, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(1200):
            j = torch.randint(len(y), (1024,))
            loss = nn.functional.binary_cross_entropy_with_logits(net(x[j])[:, 0], y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            return (
                torch.cat([net(a) for a in x.split(4096)])
                .sigmoid()
                .numpy()
                .reshape(freq.shape)
            )


def render(shape, groups):
    mask = np.zeros(shape, np.uint8)
    for lines in groups:
        cv.polylines(mask, list(np.rint(lines).astype(np.int32)), False, 1, 4)
    return mask.astype(bool)


def support(lines, frequency):
    points = lines[:, :1] + np.linspace(0, 1, 24)[None, :, None] * (
        lines[:, 1:] - lines[:, :1]
    )
    x, y = np.int32(np.rint(points)).transpose(2, 0, 1)
    h, w = frequency.shape
    return frequency[y.clip(0, h - 1), x.clip(0, w - 1)].mean(1)


@dataclass
class EdgePresence:
    labels: np.ndarray
    rarity: np.ndarray
    frequency: np.ndarray
    learned: np.ndarray | None
    limits: np.ndarray

    def groups(self, image):
        lines, ids = segments(image, self.labels)
        for k in np.unique(ids):
            subset = lines[ids == k]
            scores, near = bundles(subset)
            weights = color_score(image, subset, self.rarity[k]) * scores[:, 0]
            yield k, subset, weights, near

    @classmethod
    def learn(cls, origin, train, val, seed, *, controls=False):
        freq = np.zeros(train.shape[1:3])
        model = cls(
            origin.labels,
            color_model(train, origin.labels),
            freq,
            None,
            np.zeros((len(origin.codes), len(MODES) if controls else 2)),
        )
        groups = []
        for image in train:
            sample = list(model.groups(image))
            freq += render(freq.shape, [lines for _, lines, _, _ in sample])
            groups.extend(sample)
        freq /= len(train)
        if controls:
            model.learned = field(freq, seed)
        for image in val:
            groups.extend(model.groups(image))
        for k, lines, w, near in groups:
            scores = model.score(lines, w, near)
            model.limits[k] = np.maximum(model.limits[k], scores.max(0))
        return model

    def score(self, lines, w, near):
        empirical = 1 - support(lines, self.frequency)
        if self.learned is None:
            return near @ (
                w[:, None] * np.column_stack([np.ones(len(lines)), empirical])
            )
        neural = 1 - support(lines, self.learned)
        return near @ (
            w[:, None]
            * np.column_stack([np.ones(len(lines)), empirical, neural, neural**2])
        )

    def masks(self, image):
        modes = MODES[: self.limits.shape[1]]
        parts = {key: [] for key in modes + tuple(JOINTS[: len(modes) - 1])}
        for k, lines, w, near in self.groups(image):
            limits = self.limits[k]
            selected = (self.score(lines, w, near) > limits) & (limits > 0)
            for name, flag in zip(modes, selected.T, strict=True):
                parts[name].append(lines[near[flag].any(0)])
            for j, name in enumerate(JOINTS[: len(modes) - 1], 1):
                flag = selected[:, 0] & selected[:, j]
                parts[name].append(lines[near[flag].any(0)])
        return {key: render(image.shape[:2], v) for key, v in parts.items()}


MODES = ("color", "count", "neural", "square")
JOINTS = ("count_joint", "joint", "square_joint")


@dataclass
class EdgeDetector:
    prior: object
    model: EdgePresence | None

    @classmethod
    def learn(cls, train, val, seed=42):
        from .component_context import ComponentContext
        from .span_support import SupportDetector

        prior = SupportDetector.learn(train, val, seed)
        stage = prior
        while not isinstance(stage, ComponentContext):
            stage = stage.prior
        scan = stage.logical
        if scan.route != "regions":
            return cls(prior, None)
        return cls(prior, EdgePresence.learn(scan.origin, train, val, seed))

    def predict(self, image):
        mask = self.prior.predict(image)
        if self.model is None or mask.any():
            return mask
        return self.model.masks(image)["count_joint"]
