"""Rank incomplete parts and predict erased material from healthy crop sets."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from moving_repair import centered, restore


def material(crops):
    """Estimate the shared footprint from typical matches and distractors."""
    n, k = crops.shape[:2]
    if n == 0 or k % 2 or k < 2:
        raise ValueError("Expected equally many positive and background crops")
    a, b = np.split(crops, 2, axis=1)
    response = abs(np.median(a, (0, 1)) - np.median(b, (0, 1)))
    _, mask = cv.threshold(np.uint8(response), 0, 1, cv.THRESH_BINARY | cv.THRESH_OTSU)
    return mask.astype(bool)


def fit(crops, seed, steps=400, *, absolute=False, full=False, restrict=True):
    footprint = torch.tensor(material(crops))
    if not footprint.any():
        return None
    output = footprint if restrict else torch.ones_like(footprint)
    x = torch.tensor(crops, dtype=torch.float32) / 255
    k = x.shape[1] // 2
    pos = x[:, :k].reshape(-1, 24, 24)
    neg = x[:, k:].reshape(-1, 24, 24)
    y, u = torch.meshgrid(
        torch.linspace(-1, 1, 24), torch.linspace(-1, 1, 24), indexing="ij"
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        encoder = nn.Sequential(nn.Flatten(), nn.Linear(576, 96), nn.SiLU())
        rank = nn.Linear(96, 1)
        decoder = nn.Linear(96, 576)
        net = nn.ModuleList([encoder, rank, decoder])
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        for _ in range(steps):
            a = pos[torch.randint(len(pos), (64,))]
            b = neg[torch.randint(len(neg), (64,))]
            angle = torch.rand(64, 1, 1) * 2 * np.pi
            mask = (
                y * angle.cos() + u * angle.sin() > torch.rand(64, 1, 1) * 1.25 - 0.35
            )
            fill = b.median(-1, keepdim=True).values.median(-2, keepdim=True).values
            partial = torch.where(mask if full else mask & footprint, fill, a)
            z = encoder(centered(torch.cat([partial, a, b])))
            scores = rank(z).flatten().reshape(3, -1)
            target = (mask & output).flatten(1).float()
            loss = nn.functional.binary_cross_entropy_with_logits(
                decoder(z[:64])[:, output.flatten()], target[:, output.flatten()]
            )
            if absolute:
                loss += (
                    nn.functional.softplus(-scores[0]).mean()
                    + nn.functional.softplus(scores[1:]).mean()
                )
            else:
                loss += nn.functional.softplus(scores[1:] - scores[0]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    @torch.no_grad()
    def apply(crops):
        z = encoder(
            centered(torch.tensor(crops, dtype=torch.float32).reshape(-1, 24, 24) / 255)
        )
        values = rank(z).numpy().reshape(crops.shape[:2])
        maps = decoder(z).sigmoid().numpy().reshape(crops.shape) * output.numpy()
        return values, maps

    return apply


def choose(base, xy, features, region, r, network, valid, query, mode):
    """Only revisit shortage warnings, preserving the original type checks."""
    original = base.predict(xy, features, region, r)
    if network is None:
        yield from original
        return
    scores, maps = network(query)
    reference, _ = network(valid)
    threshold = reference.max()
    for (reason, mask), points, row, probs in zip(
        original, xy, scores, maps, strict=True
    ):
        if reason == "missing":
            j = row.argmax() if mode == "rank" else (probs > 0.5).sum((1, 2)).argmax()
            if row[j] > threshold:
                yield (
                    "partial",
                    restore(region.shape, points[j], round(1.5 * r), probs[j]),
                )
                continue
        yield reason, mask
