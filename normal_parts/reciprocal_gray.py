"""Use healthy color traces as supervision for intensity-only span segmentation."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch import nn

from .reciprocal_section import trace


def unfamiliar(colors, n):
    """Compare nearest healthy appearance with separation among healthy colors."""
    distances = cdist(colors, colors[:n])
    cutoff = cv.threshold(
        np.uint8(np.clip(distances[:n] * 127, 0, 255)), 0, 1, cv.THRESH_OTSU
    )[0]
    return distances.min(1) > cutoff / 127


def features(image):
    a = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f") / 255
    values = [a]
    for size in [(5, 5), (11, 3), (21, 5), (3, 11), (11, 11), (23, 23)]:
        mean = cv.blur(a, size)
        sd = np.sqrt(np.maximum(cv.blur(a * a, size) - mean * mean, 0))
        values.extend([mean, sd])
    return np.stack(values, 2)


def samples(train, gaps, axis, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for image, gap in zip(train, gaps, strict=True):
        item = trace(image, gap, axis)
        if item is None:
            continue
        im = image.swapaxes(0, 1) if axis else image
        inside = slice(item.pad, -item.pad)
        mask = item.mask[:, inside]
        if mask.all() or not mask.any():
            continue
        feat = features(im[:, item.left : item.left + item.mask.shape[1]])[:, inside]
        for label in (False, True):
            ids = np.flatnonzero(mask == label)
            rows.append(feat.reshape(-1, feat.shape[2])[rng.choice(ids, 40)])
    return np.stack(rows) if rows else None


@dataclass
class Segmenter:
    mean: torch.Tensor
    scale: torch.Tensor
    net: nn.Module

    @torch.no_grad()
    def mask(self, feat):
        x = (torch.as_tensor(feat) - self.mean) / self.scale
        return self.net(x).squeeze(2).numpy() > 0


def fit(rows, seed, linear=False, steps=250):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        d = rows.shape[-1]
        x = torch.tensor(rows.reshape(-1, d))
        y = (
            torch.arange(len(rows))
            .remainder(2)
            .float()
            .repeat_interleave(rows.shape[1])
        )
        net = (
            nn.Linear(d, 1)
            if linear
            else nn.Sequential(nn.Linear(d, 24), nn.SiLU(), nn.Linear(24, 1))
        )
        model = Segmenter(x.mean(0), x.std(0).clip(min=0.01), net)
        z = (x - model.mean) / model.scale
        opt = torch.optim.AdamW(net.parameters(), lr=0.025)
        for _ in range(steps):
            i = torch.randint(len(x), (512,))
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(z[i]).flatten(), y[i]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model


def longest(mask):
    n, lab, stats, _ = cv.connectedComponentsWithStats(mask.astype("uint8"))
    if n < 2:
        return 0.0, np.zeros_like(mask)
    j = 1 + stats[1:, 2].argmax()
    return float(stats[j, 2] / mask.shape[1]), lab == j


def crop(image, gap, axis):
    im = image.swapaxes(0, 1) if axis else image
    cols = np.flatnonzero(gap[0])
    if not len(cols):
        return None
    scale = im.shape[1] / gap.shape[1]
    left, right = round(cols[0] * scale), round((cols[-1] + 1) * scale)
    return left, features(im[:, left:right])


def compare(train, val, test, gaps, axis, colors, eligible, seed):
    n, k = len(train), len(train) + len(val)
    novel = unfamiliar(colors, n)
    candidates = np.flatnonzero(eligible & novel[k:])
    if not len(candidates):
        return {}
    rows = samples(train, gaps[:n], axis, seed)
    if rows is None:
        return {}
    models = {
        name: fit(rows, seed, linear)
        for name, linear in [("linear", True), ("neural", False)]
    }
    limits = {name: [] for name in models}
    for i, im in enumerate(val):
        part = crop(im, gaps[n + i], axis)
        if part is None:
            continue
        for name, model in models.items():
            mask = model.mask(part[1])
            intact = longest(mask)[0]
            # A central occlusion gives a negative control with the same background.
            w = mask.shape[1]
            mask[:, w // 3 : 2 * w // 3] = False
            limits[name].append((intact, longest(mask)[0]))
    thresholds = {}
    for name, pairs in limits.items():
        if pairs:
            intact, broken = np.array(pairs).T
            if intact.min() > broken.max():
                thresholds[name] = (intact.min() + broken.max()) / 2
    changes = {name: {} for name in thresholds}
    for i in candidates:
        part = crop(test[i], gaps[k + i], axis)
        if part is None:
            continue
        left, feat = part
        for name, threshold in thresholds.items():
            fraction, span = longest(models[name].mask(feat))
            if fraction > threshold:
                result = np.zeros(test[i].shape[:2], bool)
                oriented = result.T if axis else result
                oriented[:, left : left + span.shape[1]] = span
                changes[name][i] = result
    return changes
