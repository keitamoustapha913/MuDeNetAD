"""Learn a fully convolutional color loss map from healthy patches."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def planes(patches):
    color = patches.astype("f")
    high = color.max(-1)
    spread = high - color.min(-1)
    # The log channel retains differences between nearly neutral pixels.
    return np.stack(
        (high / 255, spread / 255, np.log1p(spread) / np.log(256.0)), axis=1
    ).astype("f")


def distort(patches, rng):
    altered = patches.copy()
    for patch in altered:
        h, w = patch.shape[:2]
        center = rng.integers([w, h])
        sides = rng.integers(3, 16, 2)
        box = cv.boxPoints(
            (tuple(map(float, center)), tuple(map(float, sides)), rng.uniform(0, 180))
        )
        shape = np.zeros((h, w), "B")
        cv.fillConvexPoly(shape, np.rint(box).astype("i"), 1)
        mask = shape > 0
        pixels = patch[mask].astype("f")
        value = (
            pixels.mean(1, keepdims=True)
            if rng.random() < 0.5
            else pixels.max(1, keepdims=True)
        )
        amount = rng.uniform(0.25, 1) if rng.random() < 0.75 else 1
        patch[mask] = np.rint(pixels + amount * (value - pixels))
    return altered, (altered != patches).any(-1)


def shift(patches, rng):
    offsets = rng.integers(-5, 6, (len(patches), 1, 1, 3), dtype=np.int16)
    return (patches + offsets).clip(0, 255).astype("B")


def fit(patches, seed, steps=600, *, jitter=False, normalize=False):
    rng = np.random.default_rng(seed)
    offsets = np.random.default_rng(seed + 1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=3, dilation=3),
            nn.SiLU(),
            nn.Conv2d(16, 1, 1),
        )
        if normalize:
            layers = []
            for layer in model:
                layers.append(layer)
                if isinstance(layer, nn.Conv2d) and layer.out_channels > 1:
                    layers.append(nn.BatchNorm2d(layer.out_channels))
            model = nn.Sequential(*layers)
        opt = torch.optim.AdamW(model.parameters(), lr=0.005)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(5.0))
        for _ in range(steps):
            batch = np.stack(
                [
                    patch[y : y + 32, x : x + 32]
                    for patch, (y, x) in zip(
                        patches[rng.integers(len(patches), size=12)],
                        rng.integers(0, 33, (12, 2)),
                        strict=True,
                    )
                ]
            )
            altered, truth = distort(batch, rng)
            if jitter:
                altered = shift(altered, offsets)
            logits = model(torch.from_numpy(planes(altered)))[:, 0]
            loss = criterion(logits, torch.from_numpy(truth.astype("f")))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def maps(model, patches):
    return np.concatenate(
        [
            model(torch.from_numpy(planes(np.stack(patches[i : i + 16]))))[
                :, 0, 10:-10, 10:-10
            ].numpy()
            for i in range(0, len(patches), 16)
        ]
    )


@torch.no_grad()
def field(model, image):
    """Exclude the seven-pixel receptive field margin from alarm decisions."""
    x = torch.from_numpy(planes(image[None]))
    result = model(x)[0, 0].numpy()
    result[:7] = result[-7:] = -np.inf
    result[:, :7] = result[:, -7:] = -np.inf
    return result


def calibrate(model, images):
    return max(field(model, image).max() for image in images)
