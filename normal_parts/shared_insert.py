"""Segment added material using simulated intrusions into normal repeated cells."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .shared_cell_detail import crops

SIDE = 64


def tiles(image, axes):
    regions = list(crops(image, axes))
    return np.stack(
        [
            cv.resize(image[r], (SIDE, SIDE), interpolation=cv.INTER_AREA)
            for r in regions
        ]
    ), regions


def insert(x, colors, matched=True):
    n, c, h, w = x.shape

    def rand():
        return torch.rand(n, 1, 1)

    y, z = torch.meshgrid(
        torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij"
    )
    a = rand() * torch.pi
    y = y - 1.8 * rand() + 0.9
    z = z - 1.8 * rand() + 0.9
    u = (a.cos() * z + a.sin() * y) / (0.18 + 0.46 * rand())
    v = (a.cos() * y - a.sin() * z) / (0.045 + 0.20 * rand())
    dist = torch.where(
        rand() < 0.7,
        torch.maximum(u.abs(), v.abs()),
        torch.sqrt(u.square() + v.square()),
    )
    alpha = ((1 - dist) * 6 + 0.5).clamp(0, 1)
    hole = (rand() < 0.25) & (u.square() + v.square() < 0.27)
    alpha[hole] = 0
    alpha[: n // 4] = 0
    color = colors[torch.randint(len(colors), (n,))][:, :, None, None]
    color = torch.where(
        (rand() < 0.45)[:, None], torch.rand(n, c, 1, 1) * 2 - 0.2, color
    )
    texture = (0.8 + 0.4 * torch.rand(n, 1, h, w)) * (0.5 + 0.5 * rand()[:, None])
    material = color * texture
    if matched:
        # Keep natural foreground tones and smooth shading for some donors.
        donor = colors[torch.randint(len(colors), (n,))][:, :, None, None]
        slope = 0.13 * torch.randn(n, 1, 1, 1)
        smooth = donor * (0.97 + slope * v[:, None].clamp(-1, 1))
        material = torch.where((rand() < 0.55)[:, None], smooth, material)
    alpha = alpha[:, None]
    return x * (1 - alpha) + material * alpha, alpha


class Segment(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.Sequential(nn.Conv2d(3, 8, 3, 2, 1), nn.SiLU())
        self.body = nn.Sequential(
            nn.Conv2d(8, 16, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(16, 24, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, 1, 1),
            nn.SiLU(),
            nn.Conv2d(24, 16, 3, 1, 1),
        )
        self.up = nn.Sequential(
            nn.Conv2d(24, 16, 3, 1, 1),
            nn.SiLU(),
            nn.Conv2d(16, 4, 1),
            nn.PixelShuffle(2),
        )

    def forward(self, x):
        z = self.down(x)
        ctx = F.interpolate(
            self.body(z), size=z.shape[2:], mode="bilinear", align_corners=False
        )
        return self.up(torch.cat((z, ctx), 1))


def inputs(batch, bg):
    return (
        torch.from_numpy((batch.astype("f") - bg) / 128)
        .permute(0, 3, 1, 2)
        .contiguous()
    )


class Intruder:
    @torch.random.fork_rng(devices=[])
    def __init__(self, train, valid, axes, seed, matched=True):
        self.axes = axes
        self.refine = not matched
        self.typical = float(
            np.median(
                [
                    (deviation(image[r]) > 32).sum()
                    for image in train[:32]
                    for r in crops(image, axes)
                ]
            )
        )
        torch.manual_seed(seed)
        data = np.concatenate([tiles(im, axes)[0] for im in train[::3]])
        self.bg = np.median(data[::5], axis=0).astype("f")
        bank = inputs(data, self.bg)
        pool = bank[::5].permute(0, 2, 3, 1).reshape(-1, 3)
        mass = pool.norm(dim=1)
        colors = pool[mass >= mass.quantile(0.94)]
        self.net = Segment()
        opt = torch.optim.AdamW(self.net.parameters(), lr=0.004)
        for _ in range(1200):
            x = bank[torch.randint(len(bank), (16,))]
            a, target = insert(x, colors, matched)
            logits = self.net(a)
            loss = F.binary_cross_entropy_with_logits(
                logits, target, pos_weight=torch.tensor(3.0)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.limit = np.max([self.rank(im)[0].max(1) for im in valid], 0)

    @torch.no_grad()
    def rank(self, im):
        batch, regions = tiles(im, self.axes)
        logits = self.net(inputs(batch, self.bg))
        prob = logits.sigmoid()
        confidence = F.avg_pool2d(logits, 5, 1, 2).flatten(1).amax(1)
        return (
            torch.stack(
                [confidence, prob.flatten(1).sum(1), (prob**3).flatten(1).sum(1)]
            ).numpy(),
            prob[:, 0].numpy(),
            regions,
        )

    def options(self, im):
        scores, prob, regions = self.rank(im)
        for j, index in enumerate(scores.argmax(1)):
            peak = scores[j, index]
            if peak <= self.limit[j]:
                continue
            r = regions[index]
            field = cv.resize(prob[index], im[r].shape[1::-1])
            if j == 1 and self.refine:
                for key, (value, candidate) in complete(im[r], field).items():
                    mask = np.zeros(im.shape[:2], bool)
                    mask[r] = candidate
                    yield key, (value / max(1, self.typical), mask)
            for t in (25, 50, 75):
                mask = np.zeros(im.shape[:2], bool)
                mask[r] = field > t / 100
                if mask.any():
                    yield f"{j}_{t}", (float(peak - self.limit[j]), mask)


def deviation(crop):
    y = crop.astype("f")
    return abs(y - np.median(y.reshape(-1, 3), 0)).max(2)


def complete(crop, field):
    delta = deviation(crop)
    support = field > 0.25
    out = {}
    for level in (18, 32, 55):
        fg = delta > level
        n, labels, stats, _ = cv.connectedComponentsWithStats(fg.astype("B"))
        if n < 2:
            continue
        hits = np.bincount(labels[fg & support], minlength=n)
        if not hits.any():
            continue
        selected = hits > stats[:, 4] * 0.4
        selected[0] = False
        mask = selected[labels]
        other = int((fg & ~support).sum())
        if mask.any():
            out["grow" + str(level)] = (other, mask)
            out["join" + str(level)] = (other, mask | support)
        out["clip" + str(level)] = (other, fg & support)
    return out
