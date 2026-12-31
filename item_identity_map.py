"""Find patches that disagree with a repeated object's inferred identity."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def expected(logits, count):
    """Infer an item's type from the remaining count when peers agree."""
    own = logits > 0
    needed = count - (own.sum(1, keepdims=True) - own.astype(int))
    return np.where((needed == 0) | (needed == 1), needed == 1, own)


def fit_patch(train, labels, seed, steps=400):
    if len(train) != len(labels) or not labels.any() or labels.all():
        raise ValueError("Both inferred identities are required")
    x = torch.tensor(train, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)
    scale, mean = torch.std_mean(x, (0, 1), unbiased=False)
    scale = scale.clamp_min(0.01)
    x = (x - mean) / scale
    groups = [torch.where(y == k)[0] for k in (0, 1)]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(x.shape[-1], 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            i = torch.cat([g[torch.randint(len(g), (512,))] for g in groups])
            j = torch.randint(x.shape[1], (len(i),))
            loss = F.binary_cross_entropy_with_logits(net(x[i, j]).flatten(), y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()

    @torch.no_grad()
    def predict(query):
        z = torch.as_tensor(query, dtype=torch.float32)
        return torch.cat(
            [net((batch - mean) / scale).squeeze(-1) for batch in z.split(32)]
        ).numpy()

    return predict


def disagreement(logits, identities, points):
    scores = logits * np.where(identities[:, None], -1.0, 1.0)
    maps = np.zeros((len(scores), 48, 48), "f")
    y, x = (points // 2).T
    maps[:, y, x] = scores
    mask = np.zeros((48, 48), "f")
    mask[y, x] = 1
    norm = cv.blur(mask, (5, 5)).clip(0.01)
    return np.stack(
        [np.where(mask > 0, cv.blur(row, (5, 5)) / norm, -np.inf) for row in maps]
    )


def project(mask, frame, shape):
    if not np.isfinite(frame).all():
        return np.zeros(shape, bool)
    transform = frame.copy()
    transform[:, :2] *= 4 / 3
    return (
        cv.warpAffine(np.uint8(mask), transform, shape[::-1], flags=cv.INTER_NEAREST)
        > 0
    )
