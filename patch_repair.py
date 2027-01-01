"""Combine learned region counts with a separate positional score per patch."""

import cv2 as cv
import torch
from torch import nn
from torch.nn import functional as F

from count_repair import train
from masked_inventory import encode, inventory, patches, unpack, vocabulary
from masked_partition import learned


def detail(image, side):
    if side == 32:
        # Match the inventory descriptors in raster order.
        return patches(image).reshape(4, 4, 8, 8, 6).transpose(1, 2).reshape(32, 32, 6)
    if side != 64:
        raise ValueError("Expected side 32 or 64")
    x = cv.resize(image, (128, 128), interpolation=cv.INTER_AREA).astype("f") / 255
    x = torch.from_numpy(x).reshape(64, 2, 64, 2, 3)
    mean = x.mean((1, 3))
    return torch.cat(
        [mean, (x.square().mean((1, 3)) - mean.square()).clamp_min(0).sqrt()], -1
    )


class Position(nn.Module):
    def __init__(self, x):
        super().__init__()
        self.register_buffer("mean", x.mean(0))
        self.register_buffer("std", x.std(0, unbiased=False).clamp_min(0.01))
        self.net = nn.Sequential(
            nn.Linear(24, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1)
        )

    def forward(self, x, sites):
        mean, std = self.mean[sites], self.std[sites]
        diff = (x - mean) / std
        return self.net(
            torch.cat([x * 4, mean * 4, std * 8, diff.asinh()], -1)
        ).squeeze(-1)


@torch.random.fork_rng(devices=[])
def contrast(bank, seed, steps=700):
    torch.manual_seed(seed)
    n, m, _ = bank.shape
    model = Position(bank)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for _ in range(steps):
        site = torch.randint(m, (512,))
        owner = torch.randint(n, (512,))
        other = (site + torch.randint(1, m, (512,))) % m
        # The same patch serves as genuine at its own site and wrong elsewhere.
        x = bank[owner, site]
        pos, neg = model(x.repeat(2, 1), torch.cat([site, other])).chunk(2)
        loss = F.softplus(pos).mean() + F.softplus(-neg).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


class Inspector:
    def __init__(self, train_images, seed):
        normal = torch.stack([patches(im) for im in train_images])
        self.centers = vocabulary(normal, seed)
        self.order = learned(normal, seed)
        self.inverse = self.order.argsort()
        self.regions = train(self.labels(normal), seed, True)
        self.models = {
            side: contrast(
                torch.stack([detail(im, side) for im in train_images]).flatten(1, 2),
                seed,
            )
            for side in (32, 64)
        }

    def labels(self, bank):
        labels = encode(bank, self.centers)
        return labels.flatten(1)[:, self.order].reshape_as(labels)

    @torch.no_grad()
    def maps(self, image):
        labels = self.labels(patches(image)[None])
        scores = self.regions(inventory(labels)).gather(2, labels)
        coarse = unpack(scores.flatten(1)[:, self.inverse])[0]
        result = {}
        for side, net in self.models.items():
            detail_score = net(
                detail(image, side).flatten(0, 1), torch.arange(side**2)
            ).reshape(side, side)
            context = (
                coarse
                if side == 32
                else coarse.repeat_interleave(2, 0).repeat_interleave(2, 1)
            )
            raw = torch.stack([context, detail_score, context + detail_score])
            smooth = F.avg_pool2d(raw, 3, 1, 1, count_include_pad=False)
            for k, value in zip(("count", "position", "sum"), smooth, strict=True):
                if k != "count" or side == 32:
                    result[k + str(side)] = value.numpy()
        return result
