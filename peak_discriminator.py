"""Learn to distinguish unusual healthy patches from simulated damage across products."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from tile_reliability import load, score


def peaks(image, mean, scale):
    field = score(image, mean, scale)
    points = np.argwhere(field == cv.dilate(field, np.ones((9, 9), "uint8")))
    y, x = points[np.argsort(-field[tuple(points.T)], kind="stable")[:8]].T
    return field, y, x


def patches(image, mean, scale, y, x):
    # Compare raw color with standardized, signed departures from the usual appearance.
    offsets = np.arange(-5, 6)
    idx = (
        np.clip(y[:, None, None] + offsets[None, :, None], 0, len(image) - 1),
        np.clip(x[:, None, None] + offsets[None, None, :], 0, image.shape[1] - 1),
    )
    obs = image[idx]
    spread = scale[idx].clip(0.006)
    return np.concatenate(
        [obs, mean[idx], spread, np.arcsinh((obs - mean[idx]) / spread)], axis=-1
    ).astype("f")


def training_rows(bank, rng, *, strengths=None):
    n = len(bank)
    if n < 3:
        raise ValueError("Too few training images")
    total = bank.sum(0, dtype=float)
    squares = np.square(bank, dtype=float).sum(0)
    for image in bank:
        mean = (total - image) / (n - 1)
        scale = np.sqrt(
            ((squares - np.square(image, dtype=float)) / (n - 1) - mean**2).clip(0)
        )
        field, y, x = peaks(image, mean, scale)
        if strengths is not None:
            strengths.append(field[y, x])
        clean = patches(image, mean, scale, y, x)
        # Pair each hard negative with damage at that same location.
        d = np.arange(-5, 6)
        radii = np.exp(rng.uniform(-0.3, 1.6, (len(y), 2, 1, 1)))
        dist = np.hypot(d[:, None] / radii[:, 0], d / radii[:, 1])
        alpha = np.clip((1 - dist) * 3 + 0.5, 0, 1)[..., None]
        delta = rng.normal(0, 0.15, (len(y), 1, 1, 1)) + rng.normal(
            0, 0.08, (len(y), 1, 1, 3)
        )
        changed = clean.copy()
        changed[..., :3] += alpha * delta
        changed[..., 0] = changed[..., 0].clip(0, 1)
        changed[..., 9:] = np.arcsinh(
            (changed[..., :3] - changed[..., 3:6]) / changed[..., 6:9]
        )
        yield np.stack([clean, changed])


def tensor(rows):
    return torch.from_numpy(rows).permute(0, 3, 1, 2).contiguous()


def fit(examples, seed, steps=350):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Conv2d(12, 16, 3),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3),
            nn.SiLU(),
            nn.AvgPool2d(2),
            nn.Flatten(),
            nn.Linear(144, 1),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        x = tensor(examples.reshape(-1, 11, 11, 12))
        for _ in range(steps):
            i = torch.randint(len(x), (128,))
            logits = model(x[i]).flatten()
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, (i >= len(x) // 2).float()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def prepare(root):
    bank = load(sorted((root / "train/good").glob("*.png")))
    scale, mean = torch.std_mean(torch.from_numpy(bank), dim=0, unbiased=False)
    return bank, mean.numpy(), scale.numpy()


def proposals(field, y, x, values, limit, grow):
    if limit < grow:
        raise ValueError("Alert threshold below growth threshold")
    _, labels = cv.connectedComponents(np.uint8(field > grow))
    chosen = labels[y, x][(values > limit) & (field[y, x] > grow)]
    return np.isin(labels, chosen)
