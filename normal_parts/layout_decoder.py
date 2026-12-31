"""Decode a hidden position from the displacements of the remaining parts."""

from dataclasses import replace

import numpy as np
import torch
from scipy.stats import binomtest
from torch import nn

from .live_layout import observe
from .set_completion import hide_one
from .soft_layout import associations


@torch.random.fork_rng(devices=[])
def fit_decoder(memory, seed):
    torch.manual_seed(seed)
    n, k, _ = memory.layouts.shape
    z = torch.tensor(memory.layouts, dtype=torch.float32)
    keep = 1 - torch.eye(k)[None, :, :, None]
    x = (z[:, None] * keep).reshape(n, k, -1)
    net = nn.Sequential(nn.Linear(k * 2, 32), nn.SiLU(), nn.Linear(32, 2 * k))
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    ix = torch.arange(k)

    def decode(t):
        # Input row j omits role j. Only train its corresponding output.
        return net(t).view(-1, k, k, 2)[:, ix, ix]

    for _ in range(250):
        loss = nn.functional.smooth_l1_loss(decode(x), z)
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()

    @torch.no_grad()
    def predict(visible):
        centers, scale, _, _, mass, offsets = associations(memory, visible)
        estimates = decode((offsets[:, None] * keep).flatten(2))
        positions = centers + estimates * scale
        roles = mass.argmin(1)
        return positions[torch.arange(len(visible)), roles].numpy()

    return predict


def prefer(gains):
    """Require a consistent direction and an improvement larger than one SE."""
    if len(gains) < 2 or not np.isfinite(gains).all():
        return False
    wins = int((gains > 0).sum())
    return bool(
        gains.mean() > gains.std(ddof=1) / np.sqrt(len(gains))
        and binomtest(wins, len(gains), alternative="greater").pvalue < 0.05
    )


def select(memory, previous, validation, seed):
    decoder = fit_decoder(memory, seed)
    x, y = hide_one(validation)
    before = previous(x)["calibrated"]
    after = decoder(x)
    gains = (
        ((before - y) ** 2 - (after - y) ** 2)
        .sum(1)
        .reshape(len(validation), -1)
        .mean(1)
    )
    return decoder, gains


def upgrade(layout, valid, seed):
    if layout is None:
        return None
    held = np.stack([layout.detector.locate(im)[0][:-1] for im in valid])
    decoder, gains = select(layout.memory, layout.predict_center, held, seed)
    if not prefer(gains):
        return layout
    centers = decoder(held[:, :-1])
    limit = min(
        observe(layout.vacancy, layout.memory, im, c)[0]
        for im, c in zip(valid, centers, strict=True)
    )

    def predict(visible):
        return {"calibrated": decoder(visible)}

    return replace(layout, predict_center=predict, limit=limit)
