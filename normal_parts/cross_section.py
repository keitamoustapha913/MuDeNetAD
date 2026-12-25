"""Estimate a strip pixel and its uncertainty from its visible cross-section."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def reference(colors):
    """Median of the other rows at each position, including ties."""
    n = len(colors)
    if n < 2:
        raise ValueError("A strip needs at least two rows")
    mid = n // 2
    if n % 2 == 0:
        low, high = np.partition(colors, [mid - 1, mid], axis=0)[mid - 1 : mid + 1]
        return np.where(colors <= low, high, low)
    low, center, high = np.partition(colors, [mid - 1, mid, mid + 1], axis=0)[
        mid - 1 : mid + 2
    ]
    return (
        np.where(colors <= low, center, low) + np.where(colors >= high, center, high)
    ) * 0.5


def profiles(obs):
    colors = obs.astype("f")
    n, width, _ = colors.shape
    typical = reference(colors)
    distance = np.minimum(np.arange(n), np.arange(n)[::-1])
    return np.column_stack(
        [
            (colors.reshape(n, -1) - 128) / 96,
            (typical.reshape(n, -1) - 128) / 96,
            np.exp(-distance / width),
        ]
    ).astype("f")


def predict(net, values, indices, width, whole=False):
    """Remove all channels of the query before predicting its color and scale."""
    mask = torch.arange(width) == indices[:, None]
    inputs = values.clone()
    pixels = inputs[:, : width * 3].reshape(-1, width, 3)
    if whole:
        pixels.zero_()
    else:
        pixels[mask] = 0
    out = net(torch.cat([inputs, mask.float()], 1))
    actual = values[:, : width * 3].reshape(-1, width, 3)[
        torch.arange(len(values)), indices
    ]
    return out[:, :3] - actual, out[:, 3:].clamp(-5, 1)


@dataclass
class CrossSection:
    net: nn.Module
    width: int
    whole: bool
    limit: float
    level: float

    @classmethod
    def learn(cls, train, validation, seed, *, steps=800, whole=False):
        if not train or not validation:
            return None
        width = train[0].shape[1]
        if width < 3:
            raise ValueError("A cross-section needs at least three pixels")
        if any(
            a.ndim != 3 or a.shape[1:] != (width, 3) or len(a) < 2
            for group in (train, validation)
            for a in group
        ):
            raise ValueError("Inconsistent strip shapes")
        values = torch.tensor(np.concatenate([profiles(obs) for obs in train]))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Linear(values.shape[1] + width, 96),
                nn.SiLU(),
                nn.Linear(96, 96),
                nn.SiLU(),
                nn.Linear(96, 48),
                nn.SiLU(),
                nn.Linear(48, 6),
            )
            opt = torch.optim.AdamW(net.parameters(), lr=0.004)
            for _ in range(steps):
                rows = torch.randint(len(values), (1024,))
                indices = torch.randint(width, (len(rows),))
                err, log = predict(net, values[rows], indices, width, whole)
                # Laplace likelihood trains the model to account for noisy edges.
                loss = (err.abs() * (-log).exp() + log).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        model = cls(net.eval(), width, whole, 0.0, 0.0)
        peaks = [
            float(model.field(obs).max())
            for group in (train, validation)
            for obs in group
        ]
        model.limit = max(peaks)
        model.level = float(np.median(peaks))
        return model

    @torch.no_grad()
    def field(self, obs):
        values = torch.from_numpy(profiles(obs))
        indices = torch.arange(self.width).repeat(len(obs))
        err, log = predict(
            self.net,
            values.repeat_interleave(self.width, 0),
            indices,
            self.width,
            self.whole,
        )
        raw = (err.abs() * (-log).exp()).mean(1).reshape(len(obs), self.width).numpy()
        if self.whole:
            raw = np.broadcast_to(raw.mean(1, keepdims=True), raw.shape)
            return cv.blur(raw, (1, self.width))
        # Edge pixels lack neighbors on both sides. Exclude them in calibration too.
        field = cv.blur(raw, (1, self.width // 2 + 1))
        field[:, [0, -1]] = 0
        return field

    def localize(self, obs):
        field = self.field(obs)
        seeds = field > self.limit
        if not seeds.any():
            return None
        _, labels = cv.connectedComponents(np.uint8(field > self.level))
        return np.isin(labels, np.unique(labels[seeds]))


def span(pair, image):
    """Follow the dominant material up to the inner edges of both supports."""
    from .landmark_pair import bins
    from .linked import sample_strip

    surface = pair.endpoints
    if surface is None:
        return None
    boxes = surface.boxes(image)
    if len(boxes) != 2:
        return None
    view = np.rot90(image) if surface.vertical else image
    start, stop = np.rint(boxes[:, 0] + boxes[:, 2] * [0.5, -0.5]).astype(int)
    if not 0 <= start < stop <= view.shape[1] or stop - start < 2 * pair.density:
        return None
    patch = view[:, start:stop]
    kinds = pair.palette[bins(patch)]
    if not kinds.any():
        return None
    mask = kinds == np.bincount(kinds.ravel())[1:].argmax() + 1
    color = np.median(patch[mask], axis=0)
    row = sample_strip(patch, mask, color, max(2, round(pair.density * 0.4)))
    if row is None:
        return None
    path, values = row
    return start, path, np.rint(values * 255).astype("uint8")


def project(shape, start, path, field):
    x, offset = np.where(field)
    y = np.rint(path[x]).astype(int) + offset - field.shape[1] // 2
    valid = (y >= 0) & (y < shape[0])
    mask = np.zeros(shape, bool)
    mask[y[valid], start + x[valid]] = True
    return mask


@dataclass
class SectionDamage:
    local: CrossSection | None
    whole: CrossSection | None

    @classmethod
    def learn(cls, pair, train, validation, seed):
        from .link_surface import sample

        def fit(extract, whole):
            def collect(images):
                return [
                    row[2]
                    for im in images
                    if (row := extract(pair, im)) is not None and len(row[2]) >= 2
                ]

            return CrossSection.learn(
                collect(train), collect(validation), seed, whole=whole
            )

        return cls(fit(sample, False), fit(span, True))

    def describe(self):
        return {
            key: {"width": model.width, "limit": model.limit, "level": model.level}
            for key, model in (("local", self.local), ("whole", self.whole))
            if model is not None
        }

    def predict(self, pair, image):
        from .link_surface import sample

        for model, extract in ((self.whole, span), (self.local, sample)):
            if model is None:
                continue
            row = extract(pair, image)
            if row is None or len(row[2]) < 2:
                continue
            start, path, obs = row
            field = model.localize(obs)
            if field is None:
                continue
            if model.whole:
                vertical = pair.endpoints.vertical
                shape = image.shape[:2]
                mask = project(shape[::-1] if vertical else shape, start, path, field)
                if vertical:
                    mask = np.rot90(mask, -1)
            else:
                mask = project(pair.size[::-1], start, path, field)
                if pair.matrix is not None:
                    mask = cv.warpAffine(
                        mask.astype("uint8"),
                        cv.invertAffineTransform(pair.matrix),
                        image.shape[1::-1],
                        flags=cv.INTER_NEAREST,
                    ).astype(bool)
            if mask.any():
                return mask, "whole_section" if model.whole else "cross_section"
        return None
