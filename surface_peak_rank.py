"""Learn whether a type-specific peak resembles a local surface injury."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from normal_parts.item_indent import indent
from normal_parts.site_depression import depression


def patches(bank, coords, indices):
    return np.stack(
        [
            cv.getRectSubPix(im, (33, 33), (float(x), float(y)))
            for im, (y, x) in zip(bank, coords[indices], strict=True)
        ]
    )


def edit(im, rng):
    # The same training simulator supplies a local target and its true position.
    altered, mask = (indent if rng.integers(2) else depression)(im, rng)
    y, x = np.nonzero(mask)
    center = (float(x.mean() + rng.normal(0, 2)), float(y.mean() + rng.normal(0, 2)))
    return cv.getRectSubPix(altered, (33, 33), center), cv.getRectSubPix(
        im, (33, 33), center
    )


def encode(batch):
    x = torch.from_numpy(np.ascontiguousarray(batch)).float().permute(0, 3, 1, 2)
    low = nn.functional.avg_pool2d(x, 7, 1, 3, count_include_pad=False)
    return torch.cat([(x - 128) / 64, (x - low) / 12], 1)


def fit(bank, peaks, labels, seed, steps=400, *, hard_examples=True):
    rng = np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(7, 12, 5, stride=2),
            nn.SiLU(),
            nn.Conv2d(12, 16, 3, stride=2),
            nn.SiLU(),
            nn.Conv2d(16, 24, 3),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(24, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)

        def logits(images, types):
            x = encode(images)
            c = torch.tensor(types, dtype=torch.float32)[:, None, None, None].expand(
                -1, 1, *x.shape[-2:]
            )
            return net(torch.cat([x, c], 1)).flatten()

        for step in range(steps):
            ids = rng.integers(len(bank), size=12)
            positives, controls = zip(*(edit(bank[j], rng) for j in ids), strict=True)
            samples = np.concatenate([positives, controls, peaks[ids]])
            samples = np.stack([np.rot90(im, rng.integers(4)) for im in samples])
            synthetic, clean, hard = logits(samples, np.tile(labels[ids], 3)).chunk(3)
            if not hard_examples:
                hard = clean
            loss = nn.functional.softplus(-synthetic).mean() + 0.5 * (
                nn.functional.softplus(clean).mean()
                + nn.functional.softplus(hard).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()

    @torch.no_grad()
    def predict(images, types):
        return np.mean(
            [logits(np.rot90(images, i, (1, 2)), types).numpy() for i in range(4)], 0
        )

    return predict
