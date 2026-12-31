"""Rank surface proposals using edits made before candidate extraction."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .material_marks import WIDE_CANDIDATES, ratings, scan


def proposals(im, region):
    return [
        hit
        for brightness in (False, True)
        for hit in scan(im, *region, candidates=WIDE_CANDIDATES, brightness=brightness)
    ]


def edits(images, arcs):
    for image, (paint, mask) in zip(images, arcs):
        alpha = cv.GaussianBlur(mask.astype("f"), (7, 7), 1.0)[..., None]
        shade = np.rint(image * (1 - 0.5 * alpha)).astype("B")
        yield paint, shade, mask


def samples(region, pairs, search=proposals):
    for paint, shade, mask in pairs:
        for image in (paint, shade):
            for (x, y, _), patch in search(image, region):
                yield patch, mask[y, x]


@torch.random.fork_rng(devices=[])
def rankfit(patches, labels, seed):
    if not len(patches):
        return None
    torch.manual_seed(seed)
    x = torch.from_numpy(np.stack(patches)).float().permute(0, 3, 1, 2) / 255.0
    y = torch.tensor(np.array(labels), dtype=torch.float32)
    model = nn.Sequential(
        nn.Conv2d(3, 8, 5, stride=2, padding=2),
        nn.BatchNorm2d(8),
        nn.SiLU(),
        nn.Conv2d(8, 12, 3, stride=2, padding=1),
        nn.BatchNorm2d(12),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=1),
        nn.SiLU(),
        nn.AdaptiveAvgPool2d((3, 3)),
        nn.Flatten(),
        nn.Linear(108, 1),
    ).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    pos = torch.where(y > 0)[0]
    if not len(pos):
        return None
    for step in range(400):
        idx = torch.cat(
            (pos[torch.randint(len(pos), (16,))], torch.randint(len(x), (48,)))
        )
        batch = x[idx].contiguous(memory_format=torch.channels_last)
        if step % 2:
            batch = batch.flip(2)
        if step % 4 < 2:
            batch = batch.flip(3)
        loss = nn.functional.binary_cross_entropy_with_logits(
            model(batch)[:, 0], y[idx]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def ranked(net, hits):
    if not hits:
        return []
    scores = ratings(net, [patch for _, patch in hits])
    return [hits[i] for i in np.argsort(-scores, kind="stable")]
