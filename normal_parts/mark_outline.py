"""Learn a local outline conditional on a confirmed surface mark."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .material_insert import sample


def makecuts(train, area, seed, n=4096):
    rng = np.random.default_rng(seed)
    points = np.argwhere(area)
    for i in range(n):
        y, x = points[rng.integers(len(points))]
        p = sample(train[i % len(train)], (x, y, rng.uniform(0, np.pi)))[24:57]
        u, v = np.indices((33, 21), dtype="f")
        u -= 16 + rng.uniform(-6, 6)
        v -= (
            10
            + rng.uniform(-1, 1)
            + u * rng.uniform(-0.25, 0.25)
            + u * u * rng.uniform(-0.025, 0.025)
        )
        t = (np.maximum(abs(u) - rng.uniform(3, 14), 0) ** 2 + v * v) < rng.uniform(
            1.5, 4.5
        ) ** 2
        a = cv.GaussianBlur(t.astype("f"), (7, 7), rng.uniform(0.5, 1.8))[:, :, None]
        target = (
            rng.uniform(35, 110) + rng.normal(0, 8, (33, 21, 3))
            if i % 2
            else p * rng.uniform(0.25, 0.68)
        )
        yield (p * (1 - a) + target * a).clip(0, 255).astype("B"), t


@torch.random.fork_rng(devices=[])
def train_outline(train, area, seed):
    px, py = zip(*makecuts(train, area, 815))
    torch.manual_seed(seed)
    x = torch.from_numpy(np.stack(px)).float().permute(0, 3, 1, 2) / 255.0
    y = torch.from_numpy(np.stack(py)).float()
    model = nn.Sequential(
        nn.Conv2d(3, 12, 3, padding=1),
        nn.BatchNorm2d(12),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=2, dilation=2),
        nn.BatchNorm2d(12),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=3, dilation=3),
        nn.BatchNorm2d(12),
        nn.SiLU(),
        nn.Conv2d(12, 8, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(8, 1, 1),
    ).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    pos = torch.where(y.sum((1, 2)) > 20)[0]
    for step in range(400):
        idx = torch.cat(
            (pos[torch.randint(len(pos), (16,))], torch.randint(len(x), (16,)))
        )
        batch = x[idx].contiguous(memory_format=torch.channels_last)
        truth = y[idx]
        if step % 2:
            batch, truth = batch.flip(2), truth.flip(1)
        if step % 4 < 2:
            batch, truth = batch.flip(3), truth.flip(2)
        scores = model(batch)[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(
            scores, truth, pos_weight=torch.tensor(5.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def logits(model, patches):
    x = torch.from_numpy(np.stack(patches)).float().permute(0, 3, 1, 2) / 255.0
    return model(x)[:, 0].numpy()


def fit(train, valid, area, seed):
    model = train_outline(train, area, seed)
    patches, truth = zip(*makecuts(valid, area, 1931, 512))
    scores = np.concatenate(
        [logits(model, patches[i : i + 64]) for i in range(0, len(patches), 64)]
    )
    truth = np.stack(truth)

    def quality(level):
        pred = scores > level
        hits = (pred & truth).sum((1, 2))
        return np.mean(2 * hits / (pred.sum((1, 2)) + truth.sum((1, 2))))

    level = max(np.arange(-1, 4.1, 0.5), key=quality)
    return model, float(level)
