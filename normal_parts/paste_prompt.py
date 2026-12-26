"""Refine a warning by practicing on synthetic insertions with incomplete prompts."""

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .discontinuity import SurfaceNet
from .outline_extension import segment
from .prompt_outline import bank


def example(image, tile, rng):
    # The patch and the object are independently drawn from normal images.
    y, x = rng.integers(np.array(image.shape[:2]) - 128 + 1)
    bg = cv.resize(
        image[y : y + 128, x : x + 128], (80, 80), interpolation=cv.INTER_AREA
    )
    center = 39.5 + rng.uniform(-7, 7, 2)
    transform = cv.getRotationMatrix2D(
        (55.5, 55.5), rng.uniform(0, 360), rng.uniform(0.7, 1.55)
    )
    transform[:, 2] += center - 55.5
    fg = cv.warpAffine(tile, transform, (80, 80))
    obj = fg[..., :3].astype("f") * rng.uniform(0.45, 1.4) + rng.uniform(-30, 30, 3)
    target = fg[..., 3].astype("f") / 255
    if rng.random() < 0.45:
        hard = np.zeros((80, 80), "uint8")
        points = np.int32(center + rng.normal(0, 10, (8, 2)))
        cv.fillConvexPoly(hard, cv.convexHull(points), 1)
        target = hard.astype("f")
    alpha = cv.GaussianBlur(target, (5, 5), rng.uniform(0.3, 1.15))
    im = np.uint8(np.clip(bg * (1 - alpha[..., None]) + obj * alpha[..., None], 0, 255))
    y, x = np.mgrid[:80, :80].astype("f")
    delta = cv.resize(
        rng.standard_normal((5, 5, 2)).astype("f"), (80, 80)
    ) * rng.uniform(0.3, 4)
    coarse = (
        cv.remap(target, x + delta[..., 0], y + delta[..., 1], cv.INTER_LINEAR) > 0.5
    )
    if rng.random() < 0.5:
        theta = rng.uniform(0, np.pi * 2)
        coarse &= (x - center[0]) * np.cos(theta) + (y - center[1]) * np.sin(
            theta
        ) < rng.uniform(-3, 9)
    else:
        if rng.random() < 0.5 and coarse.any():
            cv.fillConvexPoly(
                mask := np.uint8(coarse),
                cv.convexHull(cv.findNonZero(np.uint8(coarse))),
                1,
            )
            coarse = mask > 0
        coarse = (
            cv.dilate(
                np.uint8(coarse), np.ones((int(rng.integers(2, 12)),) * 2, np.uint8)
            )
            > 0
        )
    return np.dstack((im, np.uint8(coarse) * 255)), target


def learn(train, seed, steps=1100):
    tiles = bank(train)
    if not tiles:
        return None
    rng = np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = SurfaceNet(4).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for i in range(steps):
            if i == steps * 4 // 5:
                opt.param_groups[0]["lr"] = 0.0006
            batch = [
                example(train[j], tiles[k], rng)
                for j, k in rng.integers([len(train), len(tiles)], size=(16, 2))
            ]
            x, y = map(np.stack, zip(*batch, strict=True))
            logits = net(torch.from_numpy(x))
            loss = F.binary_cross_entropy_with_logits(
                logits, F.avg_pool2d(torch.from_numpy(y), 2)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def proposals(net, image, prior):
    field = segment(net, image, prior)
    if field is None:
        return {}
    return {str(level): field > level for level in (0.25, 0.5, 0.75, 0.9)}
