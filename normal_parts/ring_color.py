"""Estimate the color of a hidden surface patch from two disjoint square rings."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

RADIUS = np.hypot(*np.mgrid[-32:32, -32:32])
INTERIOR = RADIUS < 27
WIDTHS = (3, 5)


def observations(crop, width):
    """Place both conditioning rings before the hidden color in each vector."""
    if width < 1 or width % 2 == 0:
        raise ValueError("Expected an odd positive patch width")
    # Integer-valued sums are exact at these scales. Subtract the hidden patch
    # before division to avoid revealing its color through rounding error.
    if min(crop.shape[:2]) <= 3 * width:
        raise ValueError("Crop too small for two surrounding rings")

    def sums(image):
        return [
            cv.boxFilter(
                image, cv.CV_32F, (w, w), normalize=False, borderType=cv.BORDER_CONSTANT
            )[::2, ::2]
            for w in (width, 3 * width, 7 * width)
        ]

    center, inner, outer = sums(crop[:, :, :3])
    # Never reflect the hidden color back into its context at a crop edge.
    a, b, d = [n[..., None] for n in sums(np.ones(crop.shape[:2], "f"))]
    first = (inner - center) / (b - a)
    second = (outer - inner) / (d - b)
    return np.concatenate([first, second, center / a - first], 2)


@dataclass
class RingPredictor:
    mean: torch.Tensor
    transform: torch.Tensor
    net: nn.Module

    def score(self, z):
        # A triangular residual transform has unit determinant. Its three
        # coefficients let the model account for correlated channel errors.
        expected, log_scale, coefficients = self.net(z[..., :6]).chunk(3, -1)
        p, q, r = (z[..., 6:] - expected).unbind(-1)
        u, v, w = coefficients.unbind(-1)
        residual = torch.stack([p, q - u * p, r - v * p - w * q], -1)
        log_scale = log_scale.clamp(-4, 3)
        return ((residual * (-log_scale).exp()).abs() + log_scale).sum(-1)

    @classmethod
    def fit(cls, values, seed, *, steps=1600):
        x = torch.from_numpy(values)
        factor = torch.linalg.cholesky(torch.cov(x.T) + 0.01 * torch.eye(9))
        # Right multiplication by an upper triangular matrix cannot mix the
        # last three (target) dimensions into the first six (predictors).
        transform = torch.linalg.inv(factor).T.triu()
        mean = x.mean(0)
        z = (x - mean) @ transform
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Linear(6, 64),
                nn.SiLU(),
                nn.Linear(64, 64),
                nn.SiLU(),
                nn.Linear(64, 9),
            )
            model = cls(mean, transform, net)
            opt = torch.optim.AdamW(net.parameters(), lr=0.004)
            for _ in range(steps):
                loss = model.score(z[torch.randint(len(z), (2048,))]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        net.eval()
        return model

    @torch.no_grad()
    def field(self, values):
        z = (torch.from_numpy(values) - self.mean) @ self.transform
        return cv.blur(self.score(z).numpy(), (3, 3))


def radial_limits(fields):
    """Estimate the normal range separately at the center and outer boundary."""
    scale = fields[:, :, INTERIOR].max(axis=(1, 2)).clip(1e-6)
    standardized = fields / scale[:, None, None, None]
    joint = standardized.min(0)
    envelope = np.full(RADIUS.shape, np.inf, "f")
    floor = np.full_like(envelope, np.inf)
    for start in range(0, 32, 4):
        band = (RADIUS >= start) & (RADIUS < start + 4)
        envelope[band] = max(1e-6, standardized[:, :, band].max())
        floor[band] = np.quantile(joint[:, band], 0.995)
    limit = (joint / envelope).max()
    alarm = envelope * max(1e-6, limit)
    return scale, np.maximum(alarm, joint.max(0)), floor


def localize(joint, alarm, floor):
    if not (joint > alarm).any():
        return None
    # More than one injury can occur on the same component. Allow separate
    # regions but exclude fragments restricted to the uncertain outer rim.
    active = joint > floor
    _, labels = cv.connectedComponents(np.uint8(active))
    keep = np.unique(labels[active & INTERIOR])
    return np.isin(labels, keep) if len(keep) else None


def refine(crop, mask, *, expand=True):
    """Separate each candidate from its immediate exterior at crop resolution."""
    colors = crop[:, :, :3].astype("f")
    result = np.zeros(colors.shape[:2], "uint8")
    _, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(mask))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (max(WIDTHS),) * 2)
    for j in range(1, len(stats)):
        # Scores were averaged over 3x3 neighborhoods.
        if stats[j, cv.CC_STAT_AREA] < 9:
            continue
        region = cv.warpAffine(
            np.uint8(labels == j),
            np.float32([[2, 0, 0], [0, 2, 0]]),
            result.shape[::-1],
            flags=cv.INTER_NEAREST,
        )
        area = cv.dilate(region, kernel) > 0
        region = region > 0
        shell = area & ~region
        if not shell.any():
            continue
        direction = colors[region].mean(0) - colors[shell].mean(0)
        contrast = colors @ direction
        lo, hi = np.percentile(contrast[area], [1, 99])
        if hi <= lo:
            continue
        image = np.uint8(np.clip((contrast - lo) * 255 / (hi - lo), 0, 255))
        threshold, _ = cv.threshold(image[area], 0, 255, cv.THRESH_OTSU)
        _, pieces = cv.connectedComponents(np.uint8(area & (image > threshold)))
        touched = np.unique(pieces[region])
        selected = np.isin(pieces, touched[touched > 0])
        # Include the patch footprint around each contrast peak.
        result |= cv.dilate(np.uint8(selected), kernel) if expand else np.uint8(selected)
    return result.astype(bool)


@dataclass
class RingModel:
    predictors: list
    scale: np.ndarray
    alarm: np.ndarray
    floor: np.ndarray

    @classmethod
    def learn(cls, train, validation, seed):
        if not len(train) or not len(validation):
            return None
        models, fields = [], []
        for width in WIDTHS:
            x = np.stack([observations(c, width) for c in train])
            model = RingPredictor.fit(x[:, INTERIOR].reshape(-1, 9), seed)
            values = [model.field(v) for v in x]
            values.extend(model.field(observations(c, width)) for c in validation)
            models.append(model)
            fields.append(np.stack(values))
        return cls(models, *radial_limits(np.stack(fields)))

    def fields(self, crop):
        return np.stack(
            [
                model.field(observations(crop, width)) / scale
                for model, width, scale in zip(
                    self.predictors, WIDTHS, self.scale, strict=True
                )
            ]
        )

    def detect(self, crop):
        return localize(self.fields(crop).min(0), self.alarm, self.floor)


@dataclass
class RingSurface:
    expand = True
    inventory: object
    models: dict

    @classmethod
    def learn(cls, inventory, train, validation, seed):
        def collect(images):
            groups = {}
            for im in images:
                found = inventory.components(im)
                if found is None:
                    continue
                for row, kind in zip(*found, strict=True):
                    groups.setdefault(int(kind), []).append(
                        inventory.surface.crop(im, row, kind)
                    )
            return groups

        groups, held = collect(train), collect(validation)
        return cls(
            inventory,
            {
                k: RingModel.learn(group, held[k], seed)
                for k, group in groups.items()
                if k in held
            },
        )

    def report(self):
        return {str(k): model.scale.tolist() for k, model in self.models.items()}

    def predict(self, image):
        found = self.inventory.components(image)
        if found is None:
            return None
        result = np.zeros(image.shape[:2], "uint8")
        for row, kind in zip(*found, strict=True):
            model = self.models.get(int(kind))
            if model is None:
                continue
            crop = self.inventory.surface.crop(image, row, kind)
            mask = model.detect(crop)
            if mask is None:
                continue
            mask = refine(crop, mask, expand=self.expand)
            x, y, r = row
            transform = np.float32([[r / 64, 0, x - r], [0, r / 64, y - r]])
            result |= cv.warpAffine(
                np.uint8(mask), transform, image.shape[1::-1], flags=cv.INTER_NEAREST
            )
        return result.astype(bool) if result.any() else None
