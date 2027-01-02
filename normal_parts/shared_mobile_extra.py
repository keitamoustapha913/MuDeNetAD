"""Find excess elongated items by learning their ends from intact pairs."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_mobile_lengths import encode, extract


def maxima(image, space):
    r = space.radius
    smooth = cv.GaussianBlur(image, (0, 0), r / 3)
    y, x = np.where((smooth == cv.dilate(smooth, np.ones((r, r), "B"))) & space.region)
    peaks = []
    for j in np.argsort(-smooth[y, x].astype("f")):
        if all((x[j] - u) ** 2 + (y[j] - v) ** 2 > r * r for u, v in peaks):
            peaks.append((x[j], y[j]))
        if len(peaks) == 10:
            break
    return np.array(peaks).reshape(-1, 2)


def views(image, points, r):
    return np.stack(
        [
            cv.resize(
                cv.getRectSubPix(
                    image, (2 * round(0.75 * r) + 1,) * 2, tuple(pt.astype(float))
                ),
                (21, 21),
            )
            for pt in points
        ]
    )


def alignments(model, image, row, points):
    """Match the two earlier region estimates to two distinct brightness peaks."""
    if len(points) < 2:
        return None
    ids = []
    headings = []
    for length in model.sizes:
        near = [v for v in row if abs(v[0] - length) <= max(1, model.radius // 4)]
        if not near:
            return None
        x, flip = encode(np.stack([extract(image, v) for v in near]), model.axis)
        scores = model.net(x).flatten().numpy()
        j = scores.argmax()
        if scores[j] < 0:
            return None
        w, _, _, cx, cy, a = near[j]
        angle = np.deg2rad(a)
        u = np.array([np.cos(angle), np.sin(angle)]) * (-1 if flip[j] else 1)
        origin = [cx, cy] - u * (w / 2 - model.radius // 2)
        distances = np.linalg.norm(points - origin, axis=1)
        if distances.min() >= round(model.radius * 0.6):
            return None
        ids.append(distances.argmin())
        headings.append((a + 180 * flip[j]) % 360)
    return (ids, headings) if len(set(ids)) == 2 else None


def targets(model, image, row, points):
    matched = alignments(model, image, row, points)
    return None if matched is None else matched[0]


@torch.random.fork_rng(devices=[])
def train(crops, labels, seed, steps=300):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(1, 8, 5, 2),
        nn.SiLU(),
        nn.Conv2d(8, 12, 3, 2),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(192, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    x = torch.tensor(crops, dtype=torch.float32) / 128 - 1
    y = torch.zeros(x.shape[:2])
    y[torch.arange(len(x))[:, None], torch.tensor(labels, dtype=torch.long)] = 1
    for j in range(steps):
        ids = torch.randint(len(x), (24,))
        a = x[ids].flatten(0, 1).rot90(j % 4, (-1, -2))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(a[:, None]).flatten(), y[ids].flatten()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.requires_grad_(False)


def normalize(x):
    delta = x - x.mean(-1, keepdims=True)
    return delta / np.linalg.norm(delta, axis=-1, keepdims=True).clip(0.01)


def aligned_medians(model, images, rows):
    bank = [(im, v) for im, row in zip(images, rows, strict=True) for v in row]
    crops = np.stack([extract(im, v) for im, v in bank])
    flip = (crops * model.axis).mean((1, 2)) < 0
    crops[flip] = crops[flip, :, ::-1]
    widths = np.array([v[0] for _, v in bank])
    return [
        np.median(
            crops[abs(widths - length) <= max(1, model.radius // 4)], axis=0
        ).astype("f")
        for length in model.sizes
    ]


def templates(model, images, rows):
    r = model.radius
    yy, xx = np.mgrid[-12:13:3, -12 : model.sizes[-1] + 8 : 3].astype("f")
    samples = []
    for length, median in zip(
        model.sizes, aligned_medians(model, images, rows), strict=True
    ):
        patch = cv.remap(
            median,
            ((xx + r // 2) * 64 / length + 16).astype("f"),
            yy + 16,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        patch[xx > length] = np.median(median[:4])
        samples.append(patch.ravel())
    angles = np.deg2rad(np.arange(0, 360, 4)).astype("f")
    c, s = np.cos(angles)[:, None, None], np.sin(angles)[:, None, None]
    grid = np.stack([c * xx - s * yy, s * xx + c * yy], -1)
    return normalize(np.stack(samples)), grid.reshape(len(grid), -1, 2)


def match(image, points, patterns, grid):
    maps = (points[:, None, None, :] + grid).reshape(-1, grid.shape[1], 2).astype("f")
    pixels = cv.remap(image, maps, None, cv.INTER_LINEAR)
    scores = (normalize(pixels.astype("f")) @ patterns.T).reshape(
        len(points), -1, len(patterns)
    )
    best = scores.max(2).argmax(1)
    matches = scores[np.arange(len(points)), best]
    return best * 360 / len(grid), matches.argmax(1), matches.max(1)


def outline(shape, points, angles, types, sizes, radius, all_parts=False):
    out = np.zeros(shape, "B")
    for origin, angle, k in zip(points, angles, types, strict=True):
        if not all_parts and (types == k).sum() < 2:
            continue
        length = sizes[k]
        direction = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
        center = origin + direction * (length / 2 - radius // 2)
        corners = cv.boxPoints(
            (tuple(center), (float(length), float(round(0.85 * radius))), float(angle))
        )
        cv.fillConvexPoly(out, corners.round().astype("i"), 1)
    return out.astype(bool)


@dataclass
class Extra:
    net: nn.Module
    space: object
    sizes: np.ndarray
    patterns: np.ndarray
    grid: np.ndarray
    minimum: float
    examples: int

    @classmethod
    def learn(cls, model, space, images, rows, seed):
        patterns, grid = templates(model, images, rows)
        bank = []
        labels = []
        quality = []
        for im, row in zip(images, rows, strict=True):
            points = maxima(im, space)
            if len(points) != 10:
                continue
            ids = targets(model, im, row, points)
            if ids is None:
                continue
            bank.append(views(im, points, space.radius))
            labels.append(ids)
            quality.extend(match(im, points[ids], patterns, grid)[2])
        if len(bank) < 8:
            return None
        net = train(np.stack(bank), labels, seed)
        return cls(
            net,
            space,
            model.sizes,
            patterns,
            grid,
            float(np.quantile(quality, 0.05)),
            len(bank),
        )

    def candidates(self, image):
        points = maxima(image, self.space)
        if not len(points):
            return points, np.empty(0)
        x = (
            torch.tensor(views(image, points, self.space.radius), dtype=torch.float32)
            / 128
            - 1
        )
        score = (
            torch.stack(
                [self.net(x.rot90(j, (-1, -2))[:, None]).flatten() for j in range(4)]
            )
            .mean(0)
            .numpy()
        )
        return points, score

    def options(self, image):
        points, score = self.candidates(image)
        if len(points) < 3:
            return {}
        ids = np.argsort(-score)[:3]
        if score[ids].min() <= 0:
            return {}
        pts = points[ids]
        angles, types, quality = match(image, pts, self.patterns, self.grid)
        args = (image.shape, pts, angles, types, self.sizes, self.space.radius)
        out = {"all": outline(*args, all_parts=True), "repeat": outline(*args)}
        if quality.min() >= self.minimum:
            out["checked"] = out["repeat"]
        return out
