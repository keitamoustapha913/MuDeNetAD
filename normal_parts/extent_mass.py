"""Estimate missing material independently of the confidence of individual centers."""

from types import SimpleNamespace

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import AreaNet, thumbnail


def material(images, pairs, seed):
    thumbs = np.stack([thumbnail(im) for im in images])
    scale = np.array(thumbs.shape[1:3][::-1]) / np.array(images[0].shape[:2][::-1])
    y, x = np.mgrid[: thumbs.shape[1], : thumbs.shape[2]]
    grid = (np.stack([x, y], 2) + 0.5) / scale
    widths = np.median(np.linalg.norm(pairs[:, 0, 0] - pairs[:, 0, 1], axis=1)) / 10
    labels = []
    for row in pairs:
        area = np.zeros(grid.shape[:2], bool)
        for start, end in row:
            d = end - start
            t = ((grid - start) * d).sum(-1) / (d @ d)
            dist = np.linalg.norm(grid - start - t[..., None] * d, axis=2)
            area |= (t >= 0) & (t <= 1) & (dist < widths)
        labels.append(area)
    inputs = torch.from_numpy(thumbs)
    target = torch.from_numpy(np.stack(labels)).float()
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        net = AreaNet(SimpleNamespace(count=2), 1).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for step in range(240):
            ids = torch.randint(len(inputs), (8,))
            a, b = inputs[ids], target[ids]
            if step % 2:
                a, b = a.flip(1), b.flip(1)
            if step % 4 < 2:
                a, b = a.flip(2), b.flip(2)
            logits = net(a * (0.85 + 0.3 * torch.rand(8, 1, 1, 1)))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, b)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def mass(net, image):
    return float(net(torch.from_numpy(thumbnail(image)[None])).sigmoid().sum())


def bounds(images):
    from .peak_set import discover, observe

    pop = discover(images[::12])
    if pop.separation <= 1:
        raise ValueError("No recurring centers")
    points = np.stack([observe(im, pop)[0][: pop.count, 1:] for im in images])
    low, high = np.int32([points.min((0, 1)), points.max((0, 1))])
    mask = np.zeros(images[0].shape[:2], "uint8")
    cv.rectangle(mask, tuple(low - 2 * pop.radius), tuple(high + 2 * pop.radius), 1, -1)
    return mask.astype(bool)
