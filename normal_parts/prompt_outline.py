"""Learn instance boundaries from perturbed prompts on unlabeled normal objects."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .data import load_normals
from .discontinuity import SurfaceNet


def foreground_regions(train):
    sample = np.stack([cv.cvtColor(im[::5, ::5], cv.COLOR_BGR2GRAY) for im in train])
    level = cv.threshold(sample.reshape(-1, 1), 0, 1, cv.THRESH_OTSU)[0]
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9))
    for im in train:
        light = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        mask = cv.morphologyEx(np.uint8(light > level), cv.MORPH_CLOSE, kernel)
        _, labels, stats, centers = cv.connectedComponentsWithStats(mask)
        for j in np.flatnonzero(stats[1:, 4] > mask.size * 0.001) + 1:
            x, y, w, h, area = stats[j]
            if (
                x * y == 0
                or x + w >= im.shape[1]
                or y + h >= im.shape[0]
                or area > mask.size * 0.05
            ):
                continue
            yield im, labels, j, centers[j], area


def bank(train):
    tiles = []
    for im, labels, j, center, area in foreground_regions(train):
        side = int(5 * np.sqrt(area))
        center = tuple(center)
        frame = cv.getRectSubPix(im, (side, side), center)
        truth = cv.getRectSubPix(np.uint8(labels == j) * 255, (side, side), center)
        tiles.append(
            cv.resize(
                np.dstack((frame, truth)), (112, 112), interpolation=cv.INTER_AREA
            )
        )
    return tiles


def example(tile, rng):
    transform = cv.getRotationMatrix2D(
        (55.5, 55.5), rng.uniform(0, 360), rng.uniform(0.7, 1.4)
    )
    transform[:, 2] += rng.uniform(-13, 13, 2) - 16
    data = cv.warpAffine(tile, transform, (80, 80), borderMode=cv.BORDER_REFLECT)
    rgb = data[:, :, :3].astype("f")
    target = data[:, :, 3].astype("f") / 255
    if rng.random() < 0.65:
        variant = rgb * rng.uniform(0.25, 1.2) + rng.uniform(-50, 50, 3)
        rgb += target[..., None] * (variant - rgb)
    hard = np.uint8(target > 0.5)
    dist = cv.distanceTransform(hard, cv.DIST_L2, 3) - cv.distanceTransform(
        1 - hard, cv.DIST_L2, 3
    )
    noise = cv.resize(
        rng.standard_normal((4, 4)).astype("f"), (80, 80), interpolation=cv.INTER_CUBIC
    )
    score = dist + rng.uniform(2, 10) * noise + rng.uniform(-4, 7)
    prompt = score > min(0, np.quantile(score, 0.985))
    return np.dstack((np.uint8(rgb.clip(0, 255)), np.uint8(prompt) * 255)), target


def learn(tiles, seed, steps=1100):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = SurfaceNet(4).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for i in range(steps):
        if i == steps * 4 // 5:
            opt.param_groups[0]["lr"] = 0.0005
        pairs = [example(tiles[k], rng) for k in rng.integers(len(tiles), size=16)]
        inputs, targets = map(np.stack, zip(*pairs, strict=True))
        logits = net(torch.from_numpy(inputs))
        target = F.avg_pool2d(torch.from_numpy(targets), 2)
        loss = F.binary_cross_entropy_with_logits(logits, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    tiles = bank(load_normals(Path(sys.argv[1]) / "train/good"))
    print(len(tiles), flush=True)
    net = learn(tiles, int(sys.argv[2]))
    torch.save(net.state_dict(), sys.argv[3])
