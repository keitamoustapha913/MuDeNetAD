"""Learn divider appearance by contrasting boundaries with cell interiors."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .grid_instances import sections
from .live_grid import shrink


def profiles(image, axes):
    im = shrink(image)
    walls = sections(im, axes)[1]
    result = []
    for l, t, r, b in walls:
        if r - l == 4:
            crop = im[t + 4 : b - 4, l - 9 : r + 9]
        else:
            crop = im[t - 9 : b + 9, l + 4 : r - 4].transpose(1, 0, 2)
        result.append(cv.resize(crop, (22, 32), interpolation=cv.INTER_AREA))
    return np.stack(result), walls


def samples(patches, offset):
    return torch.from_numpy(
        patches[:, :, offset : offset + 8].astype("f") / 128
    ).flatten(2)


@torch.random.fork_rng(devices=[])
def fit(patches, seed):
    torch.manual_seed(seed)
    x = torch.cat([samples(patches, i).flatten(0, 1) for i in (7, 0, 14)])
    y = (torch.arange(len(x)) < len(x) // 3).float()
    net = nn.Sequential(nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1))
    optim = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(400):
        idx = torch.randint(len(x), (256,))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x[idx]).flatten(), y[idx]
        )
        optim.zero_grad()
        loss.backward()
        optim.step()
    return net.eval()


class Dividers:
    def __init__(self, axes, train, valid, seed):
        self.axes = axes
        self.net = fit(train, seed) if seed is not None else None
        self.limit = self.strength(valid).min()

    @torch.no_grad()
    def strength(self, patches):
        x = samples(patches, 7)
        if self.net is None:
            v = x.view(len(x), 32, 8, 3).amin(-1).amax(-1)
        else:
            v = self.net(x).squeeze(-1)
        return v.median(1).values.numpy()

    def predict(self, image):
        patches, walls = profiles(image, self.axes)
        out = np.zeros(shrink(image).shape[:2], np.uint8)
        for v, (l, t, r, b) in zip(self.strength(patches), walls, strict=True):
            if v < self.limit:
                out[t:b, l:r] = 1
        return cv.resize(out, image.shape[1::-1], interpolation=cv.INTER_NEAREST) > 0


class ArrayInspector:
    def __init__(self, cells, dividers):
        self.cells = cells
        self.dividers = dividers

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_cells import Cells, discover, tiles

        axes = discover(train)
        if axes is None:
            return None

        def groups(fn):
            return [
                np.concatenate([fn(im, axes)[0] for im in group])
                for group in (train, valid)
            ]

        return cls(
            Cells(axes, *groups(tiles), seed), Dividers(axes, *groups(profiles), seed)
        )

    def predict(self, image):
        return self.cells.predict(image) | self.dividers.predict(image)
