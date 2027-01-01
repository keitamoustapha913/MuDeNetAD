"""Learn whether the center texture belongs with the surrounding material."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from normal_parts.data import read
from tile_expectation import colors


def neighborhoods(image):
    signal = colors(image[None]).numpy()[0]
    h, w = signal.shape[:2]
    raw = np.concatenate([signal, signal**2], axis=-1)
    previous = 0
    area = 0
    rings = []
    for side in (9, 27, 57):
        total = cv.boxFilter(
            raw, cv.CV_64F, (side, side), normalize=False, borderType=cv.BORDER_CONSTANT
        )[1::3, 1::3]
        count = cv.boxFilter(
            np.ones((h, w), "f"),
            cv.CV_64F,
            (side, side),
            normalize=False,
            borderType=cv.BORDER_CONSTANT,
        )[1::3, 1::3, None]
        mass = count - area
        if (mass <= 0).any():
            raise ValueError("Image too small for disjoint context")
        mean, square = np.split((total - previous) / mass, 2, axis=-1)
        spread = np.sqrt((square - mean**2).clip(0))
        rings.append(np.concatenate([mean, np.log1p(255 * spread)], axis=-1))
        previous, area = total, count
    return np.stack(rings, axis=2).astype("f")


def samples(roots, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for root in roots:
        paths = sorted((root / "train/good").glob("*.png"))
        for index in rng.permutation(len(paths))[:64]:
            grid = neighborhoods(read(paths[index])).reshape(-1, 3, 6)
            rows.append(grid[rng.integers(len(grid), size=512)])
    return np.stack(rows)


def exchange(batch):
    # Exchange centers only within the same photograph.
    out = batch.clone()
    out[:, :, 0] = batch[:, :, 0].roll(1, dims=1)
    return out


@torch.random.fork_rng(devices=[])
def train(rows, seed, steps=700):
    torch.manual_seed(seed)
    clean = torch.as_tensor(rows)
    center = clean.mean((0, 1))
    scale = clean.std((0, 1)).clamp_min(0.001)
    clean = (clean - center) / scale
    pairs = torch.stack([clean, exchange(clean)]).reshape(2, -1, 3, 6)
    models = {}
    for name, subset in [
        ("color", slice(0, 3)),
        ("texture", slice(3, 6)),
        ("both", slice(None)),
    ]:
        x = pairs[..., subset].flatten(2)
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Linear(x.shape[-1], 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        generator = torch.Generator().manual_seed(seed)
        for _ in range(steps):
            i = torch.randint(x.shape[1], (512,), generator=generator)
            logits = model(x[:, i]).squeeze(-1)
            loss = (
                nn.functional.softplus(logits[0]) + nn.functional.softplus(-logits[1])
            ).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        models[name] = (subset, model.eval())
    return center, scale, models


@torch.no_grad()
def scores(grid, fitted):
    center, scale, models = fitted
    x = (torch.as_tensor(grid) - center) / scale
    return {
        name: net(x[..., subset].flatten(-2)).squeeze(-1).numpy()
        for name, (subset, net) in models.items()
    }


def candidates(image, fits):
    grid = neighborhoods(image)
    fields = {}
    for seed, fitted in fits.items():
        for name, field in scores(grid, fitted).items():
            fields[f"{name}_{seed}"] = field
    for name, field in fields.items():
        response = cv.GaussianBlur(field, (0, 0), 2 / 3)
        y, x = np.nonzero(response == cv.dilate(response, np.ones((9, 9), "B")))
        ids = np.argsort(-response[y, x], kind="stable")[:8]
        yield (
            name,
            [
                (int(3 * i + 1), int(3 * j + 1), float(response[i, j]))
                for i, j in zip(y[ids], x[ids], strict=True)
            ],
        )
