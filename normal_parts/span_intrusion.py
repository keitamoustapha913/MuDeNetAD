"""Learn foreign material in the gap between recurring linked parts."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .path_student import crop

POSITIVE_WEIGHT = 5.0
HALO = 6  # Minimum margin for the pooled peak search.


@torch.random.fork_rng(devices=[])
def fit_noise(samples, width, seed, *, context=False, copies=False, steps=450):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    size = round(4 * width)
    pool = []
    for patch in samples:
        for _ in range(4):
            y, x = rng.integers(np.array(patch.shape[:2]) - size + 1)
            pool.append(patch[y : y + size, x : x + size])
    views = (
        torch.tensor(np.stack(pool), dtype=torch.float32).permute(0, 3, 1, 2) / 127.5
        - 1
    )
    dilations = (1, 2, 4, 8, 2) if context else (1, 2, 3)
    layers = []
    channels = 3
    for i, dilation in enumerate(dilations):
        out = 8 if i == len(dilations) - 1 else 12
        layers.extend(
            [
                nn.Conv2d(channels, out, 3, padding=dilation, dilation=dilation),
                nn.SiLU(),
            ]
        )
        channels = out
    net = nn.Sequential(*layers, nn.Conv2d(channels, 1, 1)).to(
        memory_format=torch.channels_last
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    axis = torch.arange(size)[None, :]
    for _ in range(steps):
        batch = views[torch.randint(len(views), (16,))]
        dx, dy = [
            ((axis - torch.rand(16, 1) * size) / (width * (0.2 + torch.rand(16, 1))))
            ** 2
            for _ in range(2)
        ]
        mask = (dx[:, None, :] + dy[:, :, None])[:, None] < 1
        noise = (
            torch.rand(16, 1, 1, 1) * 2
            - 1
            + torch.randn(16, 3, 1, 1) * 0.15
            + torch.randn(16, 1, size, size) * torch.rand(16, 1, 1, 1) * 0.4
        )
        if copies:
            # Preserve natural texture inside the corruption. Its placement
            # relative to neighboring material is the cue to learn.
            noise[:12] = batch[:12].roll(1, 0)
        mix = torch.where(mask, noise.clamp(-1, 1), batch)
        logits = net(mix)
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, mask.float(), pos_weight=torch.tensor(POSITIVE_WEIGHT)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def pred(patch):
        x = torch.tensor(patch, dtype=torch.float32).permute(2, 0, 1) / 127.5 - 1
        return net(x[None])[0, 0].sigmoid().numpy()

    return pred


def peak(score, width):
    # Avoid learning from padding. Keep the whole averaging window inside.
    field = cv.blur(score, (width, width))
    margin = max(HALO, width // 2)
    if min(score.shape) <= 2 * margin:
        return None
    inner = field[margin:-margin, margin:-margin]
    y, x = np.unravel_index(inner.argmax(), inner.shape)
    return float(inner[y, x]), (int(y + margin), int(x + margin))


def outline(shape, start, score, center):
    # Undo the positive-class loss weight at the equal-odds decision point.
    field = cv.resize(score, None, fx=2, fy=2)
    mask = field > POSITIVE_WEIGHT / (1 + POSITIVE_WEIGHT)
    _, ids = cv.connectedComponents(mask.astype("B"))
    y, x = center
    label = ids[2 * y, 2 * x]
    if not label:
        return None
    output = np.zeros(shape, bool)
    h = min(shape[0], len(field))
    w = min(shape[1] - 2 * start, field.shape[1])
    output[:h, 2 * start : 2 * start + w] = ids[:h, :w] == label
    return output


@dataclass
class Intrusion:
    network: object
    turns: int
    width: int
    limit: float

    @classmethod
    def fit(cls, data, seed, *, context=False, copies=None, steps=None):
        if data is None:
            return None
        turns, images, _, tracks = data
        width = round(float(np.median([row[2] for row in tracks["train"]])))
        if width < 1:
            return None
        samples = [
            crop(im)[1] for group in ("train", "validation") for im in images[group]
        ]
        if any(min(p.shape[:2]) < max(4 * width, 2 * HALO + 1) for p in samples):
            return None
        net = fit_noise(
            samples[: len(images["train"])],
            width,
            seed,
            context=context,
            copies=context if copies is None else copies,
            steps=(700 if context else 450) if steps is None else steps,
        )
        limit = max(peak(net(p), width)[0] for p in samples)
        return cls(net, turns, width, limit)

    def propose(self, image):
        rotated = np.rot90(image, self.turns)
        region = crop(rotated)
        if region is None or min(region[1].shape[:2]) <= 2 * HALO:
            return None
        start, patch = region
        score = self.network(patch)
        best = peak(score, self.width)
        if best is None or best[0] <= self.limit:
            return None
        mask = outline(rotated.shape[:2], start, score, best[1])
        return None if mask is None else np.rot90(mask, -self.turns)

    def fill(self, image, prior):
        if prior.any():
            return prior
        mask = self.propose(image)
        return prior if mask is None else mask
