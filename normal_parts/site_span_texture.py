"""Recheck apparent absence with a color-independent predictor of span texture."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .bridge import ends, span


def interval(bridge, image):
    boxes = ends(image, bridge.cut, bridge.response)
    if len(boxes) != 2:
        return None
    left = boxes[0][0] + boxes[0][2]
    right = boxes[1][0]
    return (left, right) if right - left >= bridge.gap * 0.75 else None


def patches(image, radius):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f") / 128
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(gray, radius, mode="edge"), (radius * 2 + 1,) * 2
    )


def centered(rows):
    x = torch.from_numpy(rows)
    return x - x.mean(1, keepdim=True)


def spanning(field):
    _, ids, stats, _ = cv.connectedComponentsWithStats(np.uint8(field > 0))
    keep = np.flatnonzero(stats[1:, cv.CC_STAT_WIDTH] > field.shape[1] * 0.75) + 1
    return np.isin(ids, keep)


@dataclass
class SpanTexture:
    net: nn.Module
    radius: int

    @classmethod
    def learn(cls, bridge, train, seed):
        radius = max(1, round(bridge.width / 2))
        rng = np.random.default_rng(seed)
        rows = []
        for image in train[::4]:
            im = bridge.orient(image)
            bounds = interval(bridge, im)
            if bounds is None:
                continue
            left, right = bounds
            mask = span(im, left, right, bridge.cut, bridge.response)
            if not mask.any() or mask.all():
                continue
            windows = patches(im[:, left:right], radius)
            for value in (False, True):
                y, x = np.nonzero(mask == value)
                i = rng.integers(len(y), size=384)
                rows.append(windows[y[i], x[i]].reshape(len(i), -1))
        if not rows:
            return None
        features = centered(np.vstack(rows))
        labels = torch.arange(len(rows)).repeat_interleave(len(rows[0])) % 2
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Linear(features.shape[1], 48),
                nn.SiLU(),
                nn.Linear(48, 16),
                nn.SiLU(),
                nn.Linear(16, 1),
            )
            optimizer = torch.optim.AdamW(net.parameters(), lr=0.006)
            for _ in range(400):
                i = torch.randint(len(features), (512,))
                loss = nn.functional.binary_cross_entropy_with_logits(
                    net(features[i]).flatten(), labels[i].float()
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        return cls(net.eval(), radius)

    @torch.no_grad()
    def field(self, region, *, stride=1):
        windows = patches(region, self.radius)[::stride, ::stride]
        rows = windows.reshape(windows.shape[0] * windows.shape[1], -1)
        return self.net(centered(rows)).numpy().reshape(windows.shape[:2])

    def refine(self, bridge, image, prior):
        im = bridge.orient(image)
        bounds = interval(bridge, im)
        if bounds is None:
            return prior
        left, right = bounds
        region = im[:, left:right]
        mask = spanning(self.field(region))
        if not mask.any():
            return prior
        result = np.zeros(im.shape[:2], bool)
        result[:, left:right] = mask
        return result.T if bridge.axis else result
