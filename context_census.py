"""Predict two component counts from distributed evidence in a healthy scene."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from moving_remainder import discover, ranks
from normal_parts.mobile_parts import gray_grid
from normal_parts.motif_space import MotifSpace
from normal_parts.patch_search import PatchSearch


def deposit(field, center, axis, length, width, scale):
    a, b = np.rint(
        (center + np.array([-1, 1])[:, None] * axis * 0.42 * length) * scale - 0.5
    ).astype(int)
    layer = np.zeros_like(field)
    cv.line(layer, tuple(a), tuple(b), 1, max(1, round(width * scale * 0.55)))
    layer = cv.GaussianBlur(layer, (5, 5), 1)
    if layer.sum() > 0:
        field += layer / layer.sum()


def prepare(train, ends=False, space=None):
    if space is None:
        search = PatchSearch.learn(train)
        if search is None:
            return None
        space = MotifSpace(search, train)
    search = space.search
    rows = [space.extract(im) for im in train]
    count = discover(ranks(rows))
    if not count:
        return None
    xs = []
    ys = []
    for im, (_, parts) in zip(train, rows, strict=True):
        if len(parts) < count:
            continue
        x = gray_grid(im)
        y = np.zeros((2, *x.shape), "f")
        scale = max(x.shape) / max(im.shape[:2])
        for _, length, width, center, axis, _ in parts[:count]:
            if ends:
                for layer, direction in zip(y, (-1, 1), strict=True):
                    point = center + direction * axis * max(0, length - width) / 2
                    deposit(layer, point, axis, 0, width, scale)
            else:
                deposit(y[0], center, axis, length, width, scale)
        for cx, cy, _ in [] if ends else search.locate(im)[:-1]:
            deposit(y[1], np.array([cx, cy]), np.zeros(2), 0, 2 * space.radius, scale)
        xs.append(x)
        ys.append(y)
    return space, count, np.stack(xs), np.stack(ys)


class Counter(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 12, 5, 2, 2),
            nn.SiLU(),
            nn.Conv2d(12, 20, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(20, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(24, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 2, 1),
        )

    def forward(self, x):
        return F.softplus(self.net(x) - 4)


@torch.random.fork_rng(devices=[])
def fit(x, y, seed, steps=1100):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Counter()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    images = torch.from_numpy(x[:, None]) / 127.5 - 1
    targets = torch.from_numpy(y)
    for _ in range(steps):
        i = torch.randint(len(x), (16,))
        a, b = rng.integers(np.array(x.shape[1:]) - 63)
        im = images[i, :, a : a + 64, b : b + 64]
        t = targets[i, :, a : a + 64, b : b + 64]
        if rng.random() < 0.5:
            im, t = im.flip(3), t.flip(3)
        k = int(rng.integers(4))
        im, t = im.rot90(k, (2, 3)), t.rot90(k, (2, 3))
        target = F.avg_pool2d(t, 4) * 16
        pred = model(im)
        loss = (pred - target * (pred + 1e-8).log()).sum((2, 3)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def estimates(model, im):
    x = torch.from_numpy(gray_grid(im))[None, None] / 127.5 - 1
    rows = []
    for k in (0, 1):
        a = x.rot90(k, (2, 3))
        batch = torch.cat([a, a.flip(2), a.flip(3), a.flip((2, 3))])
        rows.append(model(batch).sum((2, 3)))
    v = torch.cat(rows)
    return torch.stack([v[0], v.mean(0)]).numpy()


class Census:
    @classmethod
    def learn(cls, train, valid, seed, ends=False):
        data = prepare(train, ends)
        if data is None:
            return None
        return cls.from_data(data, valid, seed)

    @classmethod
    def from_data(cls, data, valid, seed):
        obj = cls()
        obj.space, obj.count, x, y = data
        obj.target = y[0].sum((1, 2))
        obj.model = fit(x, y, seed)
        obj.healthy = np.stack([estimates(obj.model, im) for im in valid])
        return obj


def thresholds(healthy, target):
    # Rows are single view and orientation average. Columns are learned inventories.
    if (
        healthy.ndim != 3
        or healthy.shape[1:] != (2, 2)
        or not np.isfinite(healthy).all()
        or (healthy < 0).any()
    ):
        raise ValueError("Invalid healthy counts")
    if (
        target.shape != (2,)
        or not np.allclose(target, np.rint(target))
        or not (target > 0).all()
    ):
        raise ValueError("Invalid inventory")
    low = healthy.min(0)
    half = np.median(healthy, 0) * (1 - 0.5 / target)
    return low, np.minimum(low, half)


def decisions(estimate, limit):
    flags = estimate < limit
    return {"single": flags[0], "mean": flags[1], "stable": flags.all(0)}
