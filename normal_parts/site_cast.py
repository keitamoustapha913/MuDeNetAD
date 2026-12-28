"""Find separated patches with the same unexpected color shift as a reflection."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def pixels(image, region, cut):
    y, x = np.nonzero(region)
    colors = image[y, x].astype("f")
    keep = colors.min(1) > cut
    colors, y, x = colors[keep], y[keep], x[keep]
    inputs = np.stack(
        [x / region.shape[1], y / region.shape[0], colors.mean(1) / 255], 1
    )
    return inputs.astype("f"), np.diff(colors, axis=1), (y, x)


def samples(images, region, cut):
    rows = []
    for im in images:
        a, b, _ = pixels(im, region, cut)
        rows.append((a[::16].copy(), b[::16].copy()))
    return tuple(np.concatenate(group) for group in zip(*rows, strict=True))


def fit(inputs, targets, seed):
    a, b = torch.from_numpy(inputs), torch.from_numpy(targets)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(600):
            ii = torch.randint(len(a), (512,))
            loss = (net(a[ii]) - b[ii]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def unusual(mark, shift, bank, choice):
    """Check comparable healthy coverage in the direction of the observed shift."""
    required = mark.sum() / 32  # at least half the area, sampled every sixteenth pixel
    seen = False
    for keys, errors in bank:
        inside = mark.ravel()[keys]
        if inside.sum() < required:
            continue
        seen = True
        if np.median(errors[choice][inside], axis=0) @ shift >= shift @ shift:
            return False
    return seen


def extend(mark, idx, residual, noise, width, bank, choice):
    # Compare each error with the typical error inside this image's warning.
    selected = mark[idx]
    if not selected.any():
        return mark
    shift = np.median(residual[selected], axis=0)
    if np.linalg.norm(shift) <= noise or not unusual(mark, shift, bank, choice):
        return mark
    matches = np.zeros(mark.shape, "f")
    # Nearest of two centers in residual space: ordinary zero or the observed shift.
    matches[idx] = 2 * (residual @ shift) > shift @ shift
    return mark | ((cv.blur(matches, (width, width)) > 0.5) & (matches > 0))


@dataclass
class Cast:
    region: np.ndarray
    cut: float
    width: int
    weights: np.ndarray
    net: nn.Module
    noise: np.ndarray
    error: np.ndarray
    bank: list
    names = ("cast_linear", "cast_neural", "cast_selected")

    @torch.no_grad()
    def residuals(self, a, b):
        return (
            b - np.column_stack([a, np.ones(len(a))]) @ self.weights,
            b - self.net(torch.from_numpy(a)).numpy(),
        )

    @classmethod
    def learn(cls, glint, train, val, seed):
        if glint is None or not len(train) or not len(val):
            return None
        a, b = samples(train, glint.region, glint.cut)
        x, y = samples(val, glint.region, glint.cut)
        if not len(a) or not len(x):
            return None
        weights = np.linalg.lstsq(np.column_stack([a, np.ones(len(a))]), b, rcond=None)[
            0
        ]
        obj = cls(
            glint.region,
            glint.cut,
            2 * (glint.scale // 8) + 1,
            weights,
            fit(a, b, seed),
            np.zeros(2),
            np.zeros(2),
            [],
        )
        for i, r in enumerate(obj.residuals(x, y)):
            obj.error[i] = np.mean(r**2)
            obj.noise[i] = np.median(np.linalg.norm(r, axis=1))
        for image in val:
            a, b, idx = pixels(image, glint.region, glint.cut)
            keys = np.ravel_multi_index(idx, glint.region.shape)[::16].copy()
            obj.bank.append((keys, obj.residuals(a[::16], b[::16])))
        return obj

    def options(self, image, prior, mark):
        if prior.any() or not mark.any():
            return [mark] * len(self.names)
        a, b, idx = pixels(image, self.region, self.cut)
        masks = [
            extend(mark, idx, r, n, self.width, self.bank, i)
            for i, (r, n) in enumerate(
                zip(self.residuals(a, b), self.noise, strict=True)
            )
        ]
        return [*masks, masks[self.error.argmin()]]
