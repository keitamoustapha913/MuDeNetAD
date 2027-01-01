"""Recover the missing end of a fragment using a bank of normal poses."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from context_cells import collect
from normal_parts.grid_instances import sections


def center(matrix):
    y, x = np.nonzero(matrix)
    return np.array([x.mean(), y.mean()])


def support(tiles, threshold):
    median = np.median(tiles, axis=0)
    color = np.ptp(median, axis=2) > threshold
    gray = median.mean(2).astype("uint8")
    # Estimate low-contrast extensions from the remaining intensity distribution.
    cutoff = cv.threshold(gray[~color], 0, 1, cv.THRESH_OTSU)[0]
    _, labels = cv.connectedComponents((gray > cutoff).astype("uint8"))
    main = np.bincount(labels[color]).argmax()
    if not main:
        raise ValueError("No consistent foreground")
    return color, labels == main, cutoff


def prototypes(body, full):
    _, x = np.indices(body.shape)
    low, high = np.where(body)[1].min(), np.where(body)[1].max()
    inputs = []
    targets = []
    visible = []
    for cut in range(low, high):
        for hide in (x <= cut, x > cut):
            seen = body & ~hide
            if seen.sum() < body.sum() * 0.25:
                continue
            for angle in range(0, 360, 5):
                c = center(seen)
                matrix = cv.getRotationMatrix2D(tuple(c), angle, 1)
                matrix[:, 2] += 32 - c
                patch = cv.warpAffine(seen.astype("f"), matrix, (65, 65))
                visible.append(
                    cv.warpAffine((full & ~hide).astype("f"), matrix, (65, 65))
                )
                inputs.append(patch[17:48, 17:48])
                targets.append(
                    cv.warpAffine((full & hide).astype("f"), matrix, (65, 65))
                )
    return (
        torch.from_numpy(np.stack(inputs)),
        np.stack(targets),
        torch.from_numpy(np.stack(visible)),
    )


@torch.random.fork_rng(devices=[])
def learn(bank, seed, steps=600):
    """Learn a representation insensitive to noise and subpixel centering error."""
    torch.manual_seed(seed)
    encoder = nn.Sequential(
        nn.Flatten(), nn.Linear(31 * 31, 128), nn.SiLU(), nn.Linear(128, 64)
    )
    opt = torch.optim.AdamW(encoder.parameters(), lr=0.002)
    for _ in range(steps):
        ids = torch.randperm(len(bank))[:96]
        x = bank[ids]
        theta = torch.eye(2, 3)[None].repeat(len(x), 1, 1)
        theta[:, :, 2] = torch.randn(len(x), 2) * 0.035
        grid = F.affine_grid(theta, x[:, None].shape, align_corners=False)
        y = F.grid_sample(x[:, None], grid, align_corners=False)[:, 0]
        y = (y + 0.10 * torch.randn_like(y)).clamp(0, 1)
        a, b = F.normalize(encoder(torch.cat((x, y)))).chunk(2)
        loss = F.cross_entropy(a @ b.T / 0.04, torch.arange(len(x)))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return encoder.eval()


def fragments(image, layout):
    xy, threshold = layout
    for l, t, r, b in sections(image, xy)[0]:
        tile = image[t:b, l:r]
        mask = np.ptp(tile, axis=2) > threshold
        if not mask.any():
            continue
        _, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype("uint8"))
        seen = labels == (1 + stats[1:, cv.CC_STAT_AREA].argmax())
        c = center(seen)
        matrix = np.eye(2, 3)
        matrix[:, 2] = 15 - c
        crop = cv.warpAffine(seen.astype("f"), matrix, (31, 31))
        yield int(seen.sum()), crop, c + [l, t], (l, t, r, b)


class Completion:
    def __init__(self, train, valid, layout):
        self.layout = layout
        tiles, _ = collect(train, layout, True, True)
        self.body, self.full, self.cutoff = support(tiles, layout[1])
        self.bank, self.targets, self.visible = prototypes(self.body, self.full)
        self.minimum = min(
            size
            for group in (train, valid)
            for im in group
            for size, *_ in fragments(im, layout)
        )

    def candidates(self, im):
        return [row for row in fragments(im, self.layout) if row[0] < self.minimum]

    def observations(self, images):
        return [(i, *row) for i, im in enumerate(images) for row in self.candidates(im)]

    @torch.no_grad()
    def infer(self, images, model=None, bounded=False, brightness=False, rows=None):
        if rows is None:
            rows = self.observations(images)
        if not rows:
            return {}
        x = torch.from_numpy(np.stack([row[2] for row in rows]))
        encode = nn.Flatten() if model is None else model
        similarities = F.normalize(encode(x)) @ F.normalize(encode(self.bank)).T
        if brightness:
            evidence = []
            for i, _, _, point, (l, t, r, b) in rows:
                gray = images[i, t:b, l:r].mean(2)
                matrix = np.eye(2, 3)
                matrix[:, 2] = 32 - point + [l, t]
                evidence.append(
                    cv.warpAffine((gray > self.cutoff).astype("f"), matrix, (65, 65))
                )
            seen = torch.from_numpy(np.stack(evidence))
            similarities += (
                F.normalize(seen.flatten(1)) @ F.normalize(self.visible.flatten(1)).T
            )
        if bounded:
            totals = self.targets.sum((1, 2))
            for idx, (_, _, _, point, cell) in enumerate(rows):
                inside = coverage(self.targets, point, cell, totals)
                similarities[idx] -= torch.from_numpy(1 - inside)
        indices = similarities.argmax(1).numpy()
        masks = {}
        for (i, _, _, point, (l, t, r, b)), j in zip(rows, indices, strict=True):
            mat = np.eye(2, 3)
            mat[:, 2] = point - [l, t] - 32
            recovered = cv.warpAffine(self.targets[j], mat, (r - l, b - t)) > 0.5
            if i not in masks:
                masks[i] = np.zeros(images[i].shape[:2], bool)
            masks[i][t:b, l:r] |= recovered
        return masks


def coverage(targets, point, cell, totals):
    """Estimate the fraction of each proposed repair that fits its compartment."""
    h, w = targets.shape[1:]
    l, t, r, b = cell
    x, y = np.rint(point).astype(int)
    left, right = np.clip([l - x + w // 2, r - x + w // 2], 0, w)
    top, bottom = np.clip([t - y + h // 2, b - y + h // 2], 0, h)
    return targets[:, top:bottom, left:right].sum((1, 2)) / totals.clip(1e-6)
