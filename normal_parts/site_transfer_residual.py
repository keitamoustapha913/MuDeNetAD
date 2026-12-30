"""Transfer a patch-level error classifier across collections with normal-only data."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .site_spectral_context import Context


def edits(data, seed):
    """Alter appearance, move regions or substitute a patch from another photo."""
    rng = np.random.default_rng(seed)
    n, h, w, _ = data.shape
    y, x = np.indices((h, w))
    changed = data.copy()
    masks = []
    for i, patch in enumerate(changed):
        cy, cx = rng.integers([h, w])
        ry, rx = np.exp(rng.uniform(0, np.log(min(h, w) / 3), 2))
        area = ((y - cy) / ry) ** 2 + ((x - cx) / rx) ** 2 <= 1
        if i % 3 == 0:
            patch[area, :3] = np.clip(patch[area, :3] + rng.normal(0, 40, 3), 0, 255)
            patch[area, 3:] *= np.exp(rng.normal(0, 0.6))
        elif i % 3 == 1:
            donor = np.roll(data[i], rng.integers(1, [h, w]), axis=(0, 1))
            patch[area] = donor[area]
        else:
            patch[area] = data[i - 1][area]
        masks.append(area)
    return changed, np.stack(masks)


@dataclass
class Reference:
    model: Context
    gains: np.ndarray
    rms: np.ndarray

    @classmethod
    def learn(cls, normal):
        fit, held = normal[:-64], normal[-64:]
        model = Context.learn(fit)
        ref = cls(model, model.analytic(0.25), None)
        residual = ref.residual(held)
        ref.rms = np.sqrt(np.mean(residual**2, axis=0)).clip(0.15)
        return ref

    def residual(self, data):
        x = self.model.flatten(data)
        basis = self.model.basis
        current = x
        for step in range(3):
            prediction = ((current @ basis.T) * self.gains) @ basis
            diff = (x - prediction).reshape(data.shape)
            if step == 2:
                break
            err = np.linalg.norm(diff, axis=-1)
            limit = 2 * np.median(err, axis=(1, 2), keepdims=True)
            weight = np.minimum(1, limit / err.clip(1e-4))
            current = prediction + (diff * weight[..., None]).reshape(x.shape)
        return np.concatenate([x.reshape(data.shape), diff], axis=-1)

    def inputs(self, data):
        z = self.residual(data)
        values = np.log1p(np.abs(z / self.rms))
        return torch.from_numpy(values.transpose(0, 3, 1, 2).copy()).float()


def training_edits(train):
    clean = train[-48:]
    modified, masks = edits(np.tile(clean, (3, 1, 1, 1)), 113)
    return clean, modified, masks


def examples(train):
    ref = Reference.learn(train[:-48])
    clean, modified, masks = training_edits(train)
    inputs = ref.inputs(np.concatenate([clean, modified]))
    truth = np.concatenate([np.zeros(clean.shape[:3], bool), masks])
    return inputs, torch.from_numpy(truth).float()


@torch.random.fork_rng(devices=[])
def fit(sources, seed, steps=240, *, dilations=(1,)):
    torch.manual_seed(seed)
    layers = [nn.Conv2d(sources[0][0].shape[1], 16, 1), nn.SiLU()]
    for d in dilations:
        layers.extend([nn.Conv2d(16, 16, 3, padding=d, dilation=d), nn.SiLU()])
    model = nn.Sequential(*layers, nn.Conv2d(16, 1, 3, padding=1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    for i in range(steps):
        x, y = sources[i % len(sources)]
        ids = torch.randint(len(x), (8,))
        logits = model(x[ids])[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, y[ids], pos_weight=torch.tensor(10.0)
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


@torch.no_grad()
def score(model, data):
    return torch.cat([model(x)[:, 0] for x in data.split(16)]).numpy()


def outlines(logits, n):
    """Separate evidence for an alarm from the extent of the affected area."""
    import cv2 as cv

    flags = []
    for width in (1, 3, 7):
        values = np.stack([cv.blur(x, (width, width)) for x in logits])
        flags.append(values[n:] > values[:n].max())
    seeds = np.logical_or.reduce(flags)
    return np.stack(
        [flags[0], seeds, expand(logits[n:], seeds), expand(logits[n:], flags[0])], 1
    )


def expand(logits, seeds):
    """Keep connected positive regions touching an above-threshold seed."""
    import cv2 as cv

    grown = seeds.copy()
    for i in np.flatnonzero(seeds.any((1, 2))):
        _, labels = cv.connectedComponents(np.uint8(logits[i] > 0))
        keep = np.unique(labels[seeds[i]])
        grown[i] |= np.isin(labels, keep[keep > 0])
    return grown
