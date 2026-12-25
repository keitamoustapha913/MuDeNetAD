"""Verify broad mobile-object alerts against learned local material appearance."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def fit(train, seed, steps=500):
    if not len(train) or min(train.shape[1:3]) <= 16:
        return None
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    rows = []
    for image in train:
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        for y, x in rng.integers(np.array(gray.shape) - 16, size=(40, 2)):
            rows.append(gray[y : y + 16, x : x + 16])
    data = np.stack(rows)
    # The brightest tenth of normal patches provide positive material examples.
    span = np.max(data, axis=(1, 2))
    cut = np.percentile(span, 90)
    pos = np.where(span >= cut)[0]
    neg = np.where(span < cut)[0]
    if min(len(pos), len(neg)) < 32:
        return None
    net = nn.Sequential(
        nn.Conv2d(1, 8, 5, 2, 2),
        nn.SiLU(),
        nn.Conv2d(8, 12, 3, 2, 1),
        nn.SiLU(),
        nn.Conv2d(12, 16, 3, 2, 1),
        nn.SiLU(),
        nn.AdaptiveMaxPool2d(1),
        nn.Flatten(),
        nn.Linear(16, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    x = torch.from_numpy(data).float()[:, None] / 128 - 1
    for _ in range(steps):
        idx = np.r_[rng.choice(pos, 32), rng.choice(neg, 32)]
        v = net(x[idx]).view(2, -1)
        loss = (
            nn.functional.softplus(-v[0]).mean() + nn.functional.softplus(v[1]).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def evidence(net, image, mask):
    """Average the strongest five percent of patch responses inside a proposal."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    ys, xs = np.where(mask)
    if not len(ys):
        return -np.inf
    obs = cv.copyMakeBorder(gray, 8, 8, 8, 8, cv.BORDER_REFLECT)
    values = []
    for i in range(0, len(xs), 512):
        rows = np.stack(
            [
                obs[y : y + 16, x : x + 16]
                for y, x in zip(ys[i : i + 512], xs[i : i + 512], strict=True)
            ]
        )
        values.append(
            net(torch.from_numpy(rows).float()[:, None] / 128 - 1).numpy().ravel()
        )
    scores = np.concatenate(values)
    count = max(1, int(np.ceil(0.05 * len(scores))))
    return float(np.partition(scores, -count)[-count:].mean())


def verify(net, image, mask, event):
    if event in ("scene_damage", "unexplained_detail") and evidence(
        net, image, mask
    ) < np.log(9):
        return np.zeros_like(mask), "none"
    return mask, event
