"""Learn local obstruction masks by inserting material into normal component views."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .compact_interior import CompactInterior, enclosed, extract


def inputs(tile, hole):
    residual = tile - F.avg_pool2d(tile, 7, 1, 3, count_include_pad=False)
    return torch.stack([tile / 128 - 1, residual / 24, hole], 1).contiguous(
        memory_format=torch.channels_last
    )


def fit(tiles, holes, seed, steps=400):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(3, 12, 5, padding=2),
        nn.SiLU(),
        nn.Conv2d(12, 16, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, padding=3, dilation=3),
        nn.SiLU(),
        nn.Conv2d(16, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 1, 1),
    )
    net = net.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    data = torch.tensor(tiles, dtype=torch.float32)
    masks = torch.tensor(holes, dtype=torch.float32)
    n = 32
    for _ in range(steps):
        idx = torch.randint(len(data), (n,))
        original = data[idx]
        hole = masks[idx]
        # Offset a patch of another normal component into the opening.
        source = data[torch.randint(len(data), (n,))]
        angle = torch.rand(n, 1, 1) * 2 * np.pi
        yy, xx = torch.meshgrid(torch.arange(48), torch.arange(48), indexing="ij")
        offset = torch.rand(n, 1, 1) * 10 + 12
        y = (yy + torch.round(offset * angle.sin()).long()) % 48
        x = (xx + torch.round(offset * angle.cos()).long()) % 48
        insert = source[torch.arange(n)[:, None, None], y, x]
        contrast = torch.rand(n, 1, 1) * 0.65 + 0.35
        target = hole.clone()
        target[::2] = 0
        alpha = F.avg_pool2d(target, 3, 1, 1) * contrast
        mixed = original * (1 - alpha) + insert * alpha
        out = net(inputs(mixed, hole))[:, 0]
        loss = F.binary_cross_entropy_with_logits(
            out, target, pos_weight=torch.tensor(4.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@dataclass
class InteriorNet:
    types: object
    holes: np.ndarray
    net: nn.Module
    limit: float

    @classmethod
    def learn(cls, types, train, val, seed):
        if types is None:
            return None
        holes = np.stack([enclosed(t) for t in types.prototypes])
        if not holes.any():
            return None
        rows = [extract(types, image) for image in train]
        tiles = np.vstack([row[0] for row in rows])
        labels = np.concatenate([row[1] for row in rows])
        with torch.random.fork_rng(devices=[]):
            net = fit(tiles, holes[labels], seed)
        model = cls(types, holes, net, 0.0)
        for split in (rows, [extract(types, image) for image in val]):
            for tiles, labels, _ in split:
                model.limit = max(model.limit, float(model.scores(tiles, labels).max()))
        return model

    @torch.no_grad()
    def scores(self, tiles, labels):
        hole = torch.tensor(self.holes[labels], dtype=torch.float32)
        logits = self.net(inputs(torch.tensor(tiles, dtype=torch.float32), hole))[:, 0]
        return ((logits * hole).sum((1, 2)) / hole.sum((1, 2)).clamp_min(1)).numpy()

    def masks(self, image):
        tiles, labels, positions = extract(self.types, image)
        values = self.scores(tiles, labels)
        blank = np.zeros(image.shape[:2], bool)
        for i in np.flatnonzero(values > self.limit):
            x, y = positions[i]
            mat = np.float32([[1, 0, x - 23.5], [0, 1, y - 23.5]])
            blank |= (
                cv.warpAffine(self.holes[labels[i]].astype("f"), mat, blank.shape[::-1])
                > 0.5
            )
        return {"neural": blank}


def agree(network, measurements):
    """Retain a neural proposal only with independent interior evidence."""
    return network & measurements


@dataclass
class InteriorAgreement:
    neural: InteriorNet
    statistics: CompactInterior

    @classmethod
    def learn(cls, types, train, val, seed):
        neural = InteriorNet.learn(types, train, val, seed)
        if neural is None:
            return None
        stats = CompactInterior.learn(types, train, val)
        return cls(neural, stats) if stats else None

    def refine(self, image, prior):
        neural = self.neural.masks(image)["neural"]
        if not neural.any():
            return prior
        proposal = agree(neural, self.statistics.masks(image)["joint"])
        return proposal if proposal.any() else prior
