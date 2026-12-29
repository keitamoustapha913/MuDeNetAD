"""Recognize a familiar moving part inside an unfamiliar material warning."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .site_cell_surfaces import align, quantize


def features(patches):
    """Preserve contrast and color strength regardless of which channel leads."""
    return torch.tensor(
        np.stack(
            [
                cv.resize(
                    np.maximum(
                        np.clip((a.max(2).astype("f") - 45) / 80, 0, 1),
                        np.clip((a.max(2).astype("f") - a.min(2) - 7) / 14, 0, 1),
                    ),
                    (96, 96),
                    interpolation=cv.INTER_AREA,
                )[32:64, 24:90]
                for a in patches
            ]
        )
    )[:, None]


@torch.random.fork_rng(devices=[])
def fit(patches, seed, steps=450):
    torch.manual_seed(seed)
    x = features(patches)
    net = nn.Sequential(
        nn.Conv2d(1, 8, 5, 2),
        nn.SiLU(),
        nn.Conv2d(8, 12, 3, 2),
        nn.SiLU(),
        nn.AdaptiveAvgPool2d((4, 8)),
        nn.Flatten(),
        nn.Linear(384, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        a = x[torch.randint(len(x), (32,))]
        b = a.clone()
        # Preserve the palette but disrupt the longitudinal arrangement.
        for _ in range(4):
            p = int(torch.randint(5, 35, (1,)))
            q = int(torch.randint(5, 35, (1,)))
            b[:, :, :, p : p + 8] = a[:, :, :, q : q + 8]
        views = torch.cat([a, b])
        views = (
            views * (torch.rand(64, 1, 1, 1) * 0.8 + 0.2)
            + torch.randn_like(views) * 0.05
        )
        z = net(views)[:, 0]
        loss = (nn.functional.softplus(-z[:32]) + nn.functional.softplus(z[32:])).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def train_review(train, val, table, typical, model, seed):
    radius = len(model[1][0][0]) // 2

    def views(images):
        return [
            a
            for im in images
            for a, _ in align(im, table[quantize(im, 32)] > 0.5, typical, radius)
        ]

    examples = views(train[::10])
    validation = views(val)
    if min(len(examples), len(validation)) < 32:
        return None
    net = fit(examples, seed)
    with torch.no_grad():
        limit = np.percentile(net(features(validation)).numpy(), 2)
    return net, limit


def match(im, mask, normal, bg, model):
    """Search the rotation bank, then return the outline and upright crop."""
    ch, bank = model
    half = len(bank[0][0]) // 2
    center = np.rint(np.column_stack(np.where(mask)[::-1]).mean(0)).astype(int)
    radius = half + round(half * 0.26)

    def crop(a):
        x, y = center
        return cv.copyMakeBorder(a, radius, radius, radius, radius, cv.BORDER_CONSTANT)[
            y : y + 2 * radius + 1, x : x + 2 * radius + 1
        ]

    obj = crop(mask.astype("f"))
    delta = cv.subtract(crop(im), crop(bg)).max(2).astype("f")
    fg = np.clip((delta - 4) / 12, 0, 1) * (1 - crop(normal))
    context = np.clip(
        (
            cv.morphologyEx(
                crop(im[:, :, ch]), cv.MORPH_TOPHAT, np.ones((7, 7), "B")
            ).astype("f")
            - 15
        )
        / 70,
        0,
        1,
    )
    best = -np.inf
    for index, (body, extension) in enumerate(bank):
        body_score = cv.matchTemplate(fg, body, cv.TM_CCORR)
        ridge_score = cv.matchTemplate(context, extension, cv.TM_CCORR)
        overlap = cv.matchTemplate(obj, body, cv.TM_CCORR)
        _, score, _, (x, y) = cv.minMaxLoc(body_score + 0.6 * overlap + 2 * ridge_score)
        if score > best:
            best = score
            result = (x, y, body, extension, index)
    x, y, body, extension, index = result
    support = (body > 0.42) | (extension > 0.45)
    silhouette = cv.dilate(np.uint8(support), np.ones((3, 3), "B"))
    projected = (
        cv.warpAffine(
            silhouette,
            np.float32(
                [[1, 0, center[0] + x - radius], [0, 1, center[1] + y - radius]]
            ),
            im.shape[1::-1],
        )
        > 0
    )
    return projected, cv.warpAffine(
        crop(im)[y : y + len(body), x : x + len(body)],
        cv.getRotationMatrix2D((half, half), -360 * index / len(bank), 1),
        body.shape,
    )


@torch.no_grad()
def complete(im, mask, normal, bg, model, review):
    if not mask.any():
        return mask
    net, limit = review
    projected, patch = match(im, mask, normal, bg, model)
    return projected if net(features([patch])).item() >= limit else mask
