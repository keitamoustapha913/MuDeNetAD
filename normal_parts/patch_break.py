"""Learn small missing regions from aligned normal component patches."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def patches(ims, pts, *, spare=True):
    return np.stack(
        [
            [
                cv.getRectSubPix(
                    cv.cvtColor(im, cv.COLOR_BGR2GRAY),
                    (64, 64),
                    tuple(p[:2].astype("f")),
                )
                for p in (row[:-1] if spare else row)
            ]
            for im, row in zip(ims, pts, strict=True)
        ]
    )


def align(x, t):
    out = []
    shifts = []
    for im in x.reshape(-1, 64, 64):
        _, _, _, (u, v) = cv.minMaxLoc(cv.matchTemplate(im, t, cv.TM_CCOEFF_NORMED))
        out.append(im[v : v + 48, u : u + 48])
        shifts.append([u - 8, v - 8])
    return np.stack(out), np.array(shifts)


def fit(x):
    t = np.median(x[:, :, 8:-8, 8:-8], axis=(0, 1)).astype("uint8")
    for _ in range(3):
        z, _ = align(x, t)
        t = np.median(z, axis=0).astype("uint8")
    return t, z


def learn(z, seed, steps=500):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(4, 12, 5, padding=2),
        nn.SiLU(),
        nn.Conv2d(12, 16, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, dilation=2, padding=2),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, dilation=3, padding=3),
        nn.SiLU(),
        nn.Conv2d(16, 1, 1),
    ).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    n = 32
    data = torch.tensor(z).float()
    sy, sx = torch.meshgrid(
        torch.arange(48) - 23.5, torch.arange(48) - 23.5, indexing="ij"
    )
    prior = data.median(0).values
    ref = (prior - prior.min()) / (prior.max() - prior.min()).clamp(min=1)

    def prepare(ims):
        smooth = F.avg_pool2d(ims, 7, 1, 3, count_include_pad=False)
        texture = F.avg_pool2d((ims - smooth).abs(), 5, 1, 2, count_include_pad=False)
        return torch.stack(
            [ims / 128 - 1, ref.expand_as(ims), (ims - smooth) / 20, texture / 10], 1
        ).contiguous(memory_format=torch.channels_last)

    def rand(a, b):
        return torch.rand(n, 1, 1) * (b - a) + a

    for i in range(steps):
        x = data[torch.randint(len(z), (n,))]
        angle = rand(0, 6.28)
        u = sx * angle.cos() + sy * angle.sin()
        v = -sx * angle.sin() + sy * angle.cos()
        width = rand(2, 9)
        mask = (abs(v - rand(-0.35, 0.35) * (u - 18)) < width) & (u > rand(0, 14))
        mask[::3] = False
        alpha = F.avg_pool2d(mask.float(), 3, 1, 1)
        back = (
            rand(18, 109)
            + rand(-1, 1) * sx
            + rand(-1, 1) * sy
            + torch.randn_like(x) * rand(1, 6)
        )
        corrupted = x * (1 - alpha) + back * alpha
        score = net(prepare(corrupted))[:, 0]
        loss = F.binary_cross_entropy_with_logits(
            score, mask.float() * (ref > 0.3).float(), pos_weight=torch.tensor(3.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def evaluate(ims):
        return torch.cat(
            [
                net(prepare(x))[:, 0].sigmoid()
                for x in torch.tensor(ims).float().split(64)
            ]
        ).numpy()

    return evaluate


def vote(model, tiles):
    total = np.zeros(tiles.shape, dtype="f")
    for flip in (False, True):
        for turn in range(4):
            view = np.rot90(tiles[:, :, ::-1] if flip else tiles, turn, (1, 2))
            raw = model(np.ascontiguousarray(view))
            restored = np.rot90(raw, -turn, (1, 2))
            total += restored[:, :, ::-1] if flip else restored
    return total / 8


def score(maps):
    return np.array([cv.blur(m, (11, 11)).max() for m in maps])


@dataclass
class PatchBreak:
    template: np.ndarray
    model: object
    limit: float

    @classmethod
    def train(cls, images, points, validation, check, seed, *, learner=learn):
        template, aligned = fit(patches(images, points))
        if np.ptp(template) == 0:
            return None
        with torch.random.fork_rng(devices=[]):
            model = learner(aligned, seed)
        if model is None:
            return None
        val, _ = align(patches(validation, check), template)
        limit = max(float(score(vote(model, rows)).max()) for rows in (aligned, val))
        return cls(template, model, limit)

    def predict(self, image, points):
        tiles, delta = align(patches([image], [points]), self.template)
        maps = vote(self.model, tiles)
        scores = score(maps)
        j = scores.argmax()
        if scores[j] <= self.limit:
            return None
        x, y = delta[j] + points[j, :2]
        mat = np.float32([[1, 0, x - 23.5], [0, 1, y - 23.5]])
        mask = cv.warpAffine(maps[j], mat, image.shape[1::-1]) > 0.5
        return mask if mask.any() else None
