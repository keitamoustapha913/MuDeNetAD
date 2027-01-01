"""Match moving components by coarse appearance before predicting local damage."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from normal_parts.site_curved import outline, peak, reduce_crop, simulate
from normal_parts.site_scar import channels


def descriptors(tiles):
    return (
        np.stack(
            [
                cv.resize(c[6:-6, 6:-6], (6, 6), interpolation=cv.INTER_AREA)
                for c in tiles
            ]
        )
        .reshape(len(tiles), -1)
        .astype("f")
        / 255
    )


class Peers:
    def __init__(self, tiles, owners):
        self.tiles = np.stack([np.rot90(tiles, i, (1, 2)) for i in range(4)]).reshape(
            -1, 48, 48, 3
        )
        self.owners = np.tile(owners, 4)
        self.bank = descriptors(self.tiles)

    def match(self, tiles, owners, count=8):
        if len(tiles) != len(owners):
            raise ValueError("Missing source identities")
        d = descriptors(tiles)
        distance = (
            (d * d).sum(1)[:, None] + (self.bank**2).sum(1)[None] - 2 * d @ self.bank.T
        )
        distance[np.asarray(owners)[:, None] == self.owners] = np.inf
        idx = np.argpartition(distance, count - 1, axis=1)[:, :count]
        if not np.isfinite(np.take_along_axis(distance, idx, axis=1)).all():
            raise ValueError("Too few independent crops")
        return idx

    def inputs(self, tiles, owners):
        for start in range(0, len(tiles), 64):
            batch = tiles[start : start + 64]
            ids = self.match(batch, owners[start : start + 64])
            peers = self.tiles[ids].astype("f")
            difference = (batch - peers.mean(1)) / (peers.std(1) + 12)
            base = np.stack([channels(c) for c in batch])
            yield torch.from_numpy(
                np.concatenate([base, difference.transpose(0, 3, 1, 2)], axis=1)
            )


def dataset(peers, tiles, owners, seed):
    rng = np.random.default_rng(seed)
    altered, labels = zip(*(simulate(tile, rng) for tile in tiles), strict=True)
    inputs = torch.cat(list(peers.inputs(np.stack(altered), owners)))
    return inputs, torch.from_numpy(np.stack(labels))[:, None]


@torch.random.fork_rng(devices=[])
def learn(data, seed, paired, steps=400):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(10, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 16, 3, padding=1, stride=2),
        nn.SiLU(),
        nn.Conv2d(16, 24, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(24, 24, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(24, 24, 3, padding=4, dilation=4),
        nn.SiLU(),
        nn.Conv2d(24, 16, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 4, 1),
        nn.PixelShuffle(2),
    ).to(memory_format=torch.channels_last)
    x, y = data
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        ids = torch.randint(len(x), (16,))
        inputs = x[ids]
        if not paired:
            inputs[:, 7:] = 0
        loss = F.binary_cross_entropy_with_logits(net(inputs), y[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.paired = paired
    return net.eval()


@torch.no_grad()
def responses(net, inputs):
    if not net.paired:
        inputs = inputs.clone()
        inputs[:, 7:] = 0
    return [cv.blur(m, (13, 13)) for m in net(inputs)[:, 0].sigmoid().numpy()]


def inspect(fields, points, shape, radius, limit):
    mask = np.zeros(shape, bool)
    best = 0.0
    for field, (x, y) in zip(fields, points, strict=True):
        strength = float(peak(field))
        best = max(best, strength)
        if strength > limit:
            r = radius
            mask[y - r : y + r, x - r : x + r] |= (
                cv.resize(outline(field).astype("f"), (2 * r, 2 * r)) > 0.5
            )
    return best, mask


def collect(images, support):
    from normal_parts.site_interior import crops

    rows = [
        (i, xy, reduce_crop(c))
        for i, im in enumerate(images)
        for xy, c in crops(im, support)
    ]
    if not rows:
        return [], [], []
    owners, points, tiles = zip(*rows, strict=True)
    return np.asarray(owners), points, np.stack(tiles)
