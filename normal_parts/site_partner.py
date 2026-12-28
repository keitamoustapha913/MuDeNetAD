"""Estimate a weak support's footprint using its partner and healthy examples."""

from dataclasses import dataclass
from itertools import chain

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .bridge import ends


def features(image, width):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f") / 128
    size = (width, width)
    mean = cv.blur(gray, size)
    variance = cv.blur(gray * gray, size) - mean * mean
    return np.stack([gray, mean, np.sqrt(variance.clip(0))], axis=2)


def learn_surface(bridge, train, seed):
    """Use the two healthy support footprints as provisional pixel labels."""
    rows = []
    rng = np.random.default_rng(seed)
    for image in train[::4]:
        im = bridge.orient(image)
        boxes = ends(im, bridge.cut, bridge.response)
        if len(boxes) != 2:
            continue
        mask = np.zeros(im.shape[:2], bool)
        for side, (x, y, w, h) in enumerate(boxes):
            start = x if side else x + w - bridge.depth
            mask[y : y + h, max(0, start) : start + bridge.depth] = True
        if not mask.any() or mask.all():
            continue
        field = features(im, max(1, round(bridge.width)))
        for value in (False, True):
            samples = field[mask == value]
            rows.append(samples[rng.integers(len(samples), size=384)])
    if not rows:
        return None
    x = torch.from_numpy(np.vstack(rows))
    labels = torch.arange(len(rows)).repeat_interleave(len(rows[0])) % 2
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 1))
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.025)
        for _ in range(400):
            i = torch.randint(len(x), (512,))
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(x[i]).flatten(), labels[i].float()
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return net.eval()


def proposal(bridge, im):
    boxes = ends(im, bridge.cut, bridge.response)
    groups = [
        [box for box in boxes if (box[0] + box[2] / 2 >= im.shape[1] / 2) == side]
        for side in (0, 1)
    ]
    if not all(groups):
        return None
    side = int(np.argmin([max(box[2] for box in group) for group in groups]))
    partner = max(groups[1 - side], key=lambda t: t[2])
    height = bridge.heights[np.argmin(abs(bridge.heights - partner[3]))]
    group = groups[side]
    edge = min(t[0] for t in group) if side else max(t[0] + t[2] for t in group)
    cx = round(edge + (1 if side else -1) * bridge.depth / 2)
    cy = round(np.mean([t[1] + t[3] / 2 for t in group]))
    return cx, cy, bridge.depth, round(height + bridge.width)


def locate(field, box, pitch):
    cx, cy, w, h = box
    scores = cv.boxFilter(field, cv.CV_32F, (w, h), borderType=cv.BORDER_CONSTANT)
    yy, xx = np.ogrid[: field.shape[0], : field.shape[1]]
    scores[(abs(yy - cy) > pitch) | (abs(xx - cx) > pitch)] = -np.inf
    y, x = np.unravel_index(scores.argmax(), scores.shape)
    if not np.isfinite(scores[y, x]):
        return None
    mask = np.zeros(field.shape, bool)
    mask[max(0, y - h // 2) : y - h // 2 + h, max(0, x - w // 2) : x - w // 2 + w] = (
        True
    )
    return mask


def inspect(bridge, image):
    im = bridge.orient(image)
    box = proposal(bridge, im)
    if box is None:
        return None
    field = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    mask = locate(field, box, bridge.pitch)
    if mask is None or not mask.any():
        return None
    strength = float(np.percentile(np.ptp(im[mask], axis=1), 90))
    return strength, mask, box


@dataclass
class Partner:
    minimum: float
    net: nn.Module | None

    @classmethod
    def learn(cls, bridge, train, validation, seed, method):
        if method not in ("direct", "learned"):
            raise ValueError(f"Unknown partner method {method}")
        strengths = [
            result[0]
            for im in chain(train, validation)
            if (result := inspect(bridge, im)) is not None
        ]
        if not strengths:
            return None
        net = learn_surface(bridge, train, seed) if method == "learned" else None
        if method == "learned" and net is None:
            return None
        return cls(min(strengths), net)

    @torch.no_grad()
    def predict(self, bridge, image, prior):
        result = inspect(bridge, image)
        if result is None or result[0] >= 0.75 * self.minimum:
            return prior
        _, mask, box = result
        if self.net is not None:
            data = features(bridge.orient(image), max(1, round(bridge.width)))
            field = self.net(torch.from_numpy(data)).sigmoid().numpy()[:, :, 0]
            mask = locate(field, box, bridge.pitch)
            if mask is None:
                return prior
        return mask.T if bridge.axis else mask
