"""Estimate which end of a repeated component broke and reconstruct the missing part."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .zone_contrast import separate
from .zone_surface import views


def samples(model, images):
    """Infer signed component axes from intact two-material silhouettes."""
    items = []
    for im in images[::3]:
        for tile, bg in zip(views(im, model.regions), model.background, strict=True):
            mask = separate(tile, bg, model.channels)
            if abs(mask.sum() / model.mass - 1) > 0.085:
                continue
            y, x = np.nonzero(mask.any(2))
            pts = np.column_stack([x, y])
            if not len(pts) or min(pts.min(), 111 - pts.max()) < 2:
                continue
            offset = pts - pts.mean(0)
            axis = np.linalg.eigh(offset.T @ offset)[1][:, -1]
            if np.mean((offset @ axis) ** 3) < 0:
                axis = -axis
            along = offset @ axis
            strong = mask[y, x, 0] > 0
            if not strong.any() or strong.all() or along[~strong].mean() < 5:
                continue
            items.append((mask, pts, strong, along, offset @ [-axis[1], axis[0]]))
    return items


def truncate(item, rng, side):
    """Remove part of the strong material with a slightly uneven cut."""
    mask, pts, strong, along, across = item
    z = mask.copy()
    t = side * (along + rng.uniform(-0.35, 0.35) * across)
    a = t[strong]
    edge = rng.uniform(a.min() + 0.23 * np.ptp(a), a.max() - 0.05 * np.ptp(a))
    keep = t + rng.normal(0, 0.35, len(t)) < edge
    if not keep[strong].any():
        keep[strong] = True
    z[tuple(pts[~keep].T[::-1])] = 0
    if rng.random() < 0.25:
        z[:, :, 1] = 0
    return z


def warp(tile, point, angle, size=112):
    mat = cv.getRotationMatrix2D(tuple(point), angle, 1)
    mat[:, 2] += size // 2 - point
    return cv.warpAffine(tile, mat, (size, size))


def crop(z, angle, jitter=0):
    center = np.argwhere(z[:, :, 0] > 0)[:, ::-1].mean(0) + jitter
    return warp(z, center, angle, 64)


def network():
    layers = []
    for i, j in [(2, 12), (12, 20), (20, 32), (32, 48)]:
        layers.extend(
            [
                nn.Conv2d(i, j, 3, 2, 1, bias=False),
                nn.BatchNorm2d(j),
                nn.SiLU(),
                nn.Conv2d(j, j, 3, 1, 1, bias=False),
                nn.BatchNorm2d(j),
                nn.SiLU(),
            ]
        )
    return nn.Sequential(
        *layers, nn.Flatten(), nn.Linear(48 * 4 * 4, 80), nn.SiLU(), nn.Linear(80, 3)
    )


def fit(model, images, seed, steps=1100):
    items = samples(model, images)
    if len(items) < 16:
        return None
    normals = [
        separate(r, b, model.channels)
        for im in images[::5]
        for r, b in zip(views(im, model.regions), model.background, strict=True)
    ]
    normals = [z for z in normals if z[:, :, 0].any()]
    if not normals:
        return None
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = network().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    # Equal counts of intact examples and edits, split across the two ends.
    sides = [0, 1, -1, 0] * 8
    targets = torch.tensor([side % 3 for side in sides])
    for step in range(steps):
        if step == int(0.8 * steps):
            opt.param_groups[0]["lr"] = 0.0004
        batch = []
        for side in sides:
            z = (
                truncate(items[rng.integers(len(items))], rng, side)
                if side
                else normals[rng.integers(len(normals))]
            )
            batch.append(crop(z, rng.uniform(0, 360), rng.normal(0, 0.8, 2)))
        pred = net(torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2))
        loss = nn.functional.cross_entropy(pred, targets)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def score(net, z):
    batch = np.stack([crop(z, a) for a in range(0, 360, 30)])
    logits = net(torch.from_numpy(batch).permute(0, 3, 1, 2)).mean(0).numpy()
    return max(logits[1:]) - logits[0], logits[1] - logits[2]


def center(m):
    moments = cv.moments(m)
    return np.array([moments["m10"], moments["m01"]]) / max(moments["m00"], 1e-8)


def reconstruct(template, observed, prior):
    """Compare complete and truncated templates in the same centered frame."""
    mass = template[:, :, 0].sum()
    frac = observed[:, :, 0].sum() / mass
    c = center(observed[:, :, 0])
    rotations = np.stack([warp(observed, c, -a) for a in range(0, 360, 3)])

    def similarity(candidate):
        # Negative squared error with the shared observation term omitted.
        weighted = candidate * np.float32([1, 3])
        return (
            2 * np.einsum("ijkl,jkl->i", rotations, weighted)
            - (weighted * candidate).sum()
        )

    baseline = similarity(warp(template, center(template[:, :, 0]), 0)).max()
    best = -np.inf
    profile = template[:, :, 0].sum(0)
    for side in (-1, 1):
        cumulative = np.cumsum(profile[::side])[::side] / mass
        for fraction in [frac - 0.055, frac, frac + 0.055, min(frac + 0.095, 1.0)]:
            k = np.argmin(abs(cumulative - fraction))
            keep = (np.arange(112) - k) * side <= 0
            cut = template * keep[None, :, None]
            pivot = center(cut[:, :, 0])
            scores = similarity(warp(cut, pivot, 0)) + side * prior
            if scores.max() > best:
                best = scores.max()
                answer = (3 * scores.argmax(), pivot, keep)
    angle, pivot, keep = answer
    mat = cv.getRotationMatrix2D(tuple(pivot), float(angle), 1)
    # Allow missing material to extend beyond the observation window.
    mat[:, 2] += c - pivot + 32
    part = cv.warpAffine(template * ~keep[None, :, None], mat, (176, 176))
    return part.sum(2), float(best - baseline)


class ZoneFragment:
    @classmethod
    def learn(cls, model, train, validation, seed):
        self = cls()
        self.contrast = model
        self.net = fit(model, train, seed)
        if self.net is None:
            return None
        self.limit = max(self.response(im)[0] for im in validation)
        return self

    def response(self, im):
        model = self.contrast
        row = views(im, model.regions)
        masks = [
            separate(r, b, model.channels)
            for r, b in zip(row, model.background, strict=True)
        ]
        j = np.argmin([z[:, :, 0].sum() for z in masks])
        z = masks[j]
        if not 0.13 * model.mass < z[:, :, 0].sum() < 0.75 * model.mass:
            return 0, None
        if self.net is not None and score(self.net, z)[0] <= 0:
            return 0, None
        # Faint material against a bright divider can vanish under subtraction.
        high, low, span = model.channels
        color = row[j][:, :, high].astype("f") - row[j][:, :, low]
        z[:, :, 1] = np.maximum(
            z[:, :, 1],
            (color > 0.11 * span) & (color < 0.52 * span) & (z[:, :, 0] == 0),
        )
        prior = score(self.net, z)[1] if self.net is not None else 0
        part, gain = reconstruct(model.template, z, prior * 0.5)
        if (part[32:144, 32:144] > 0.22).sum() < 0.1 * model.mass:
            return 0, None
        x, y, n = model.regions[j]
        mat = np.float32(
            [[n / 112, 0, x - 32 * n / 112], [0, n / 112, y - 32 * n / 112]]
        )
        mask = cv.warpAffine(part, mat, im.shape[1::-1]) > 0.22
        return gain, mask

    def predict(self, im):
        gain, mask = self.response(im)
        return mask if gain > self.limit else None
