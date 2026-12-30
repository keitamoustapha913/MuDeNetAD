"""Learn to locate synthetic changes within automatically discovered items."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import site_item_tone as items

POLICIES = ("joint_item", "validation_limit", "healthy_limit")


def crop(im, pts, radius):
    side = 2 * round(radius) + 1
    return np.stack(
        [
            cv.resize(
                cv.getRectSubPix(im, (side, side), tuple(map(float, p[:2]))),
                (80, 80),
                interpolation=cv.INTER_AREA,
            )
            for p in pts
        ]
    )


def encode(crops):
    return (
        torch.from_numpy(
            crops.reshape(-1, 80, 80, 3).transpose(0, 3, 1, 2).copy()
        ).float()
        / 64
        - 1.5
    )


@torch.random.fork_rng(devices=[])
def fit(x, seed, steps=700):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(3, 12, 5, 2, 2),
        nn.SiLU(),
        nn.Conv2d(12, 16, 3, 2, 1),
        nn.SiLU(),
        nn.Conv2d(16, 24, 3, 1, 1),
        nn.SiLU(),
        nn.Conv2d(24, 24, 3, 1, 2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(24, 16, 3, 1, 1),
        nn.SiLU(),
        nn.Conv2d(16, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    grid = torch.arange(80) - 39.5
    n = 24

    def rand():
        return torch.rand(n, 1, 1, 1)

    for step in range(steps):
        im = x[torch.randint(len(x), (n,))]
        im = torch.rot90(im, int(torch.randint(4, ())), (-2, -1))
        dy = grid[:, None] - (rand() - 0.5) * 52
        dx = grid[None, :] - (rand() - 0.5) * 52
        a = rand() * 6.28
        u = dx * a.cos() + dy * a.sin()
        v = dy * a.cos() - dx * a.sin()
        t = (u / (3 + rand() * 12)) ** 2 + (v / (1 + rand() * 8)) ** 2
        mask = (
            (
                1
                - t
                + F.interpolate(torch.randn(n, 1, 10, 10), size=80, mode="bilinear")
                * 0.3
            )
            * (2 + rand() * 10)
        ).sigmoid()
        shift = (rand() - 0.55) * 2 + torch.randn(n, 3, 1, 1) * 0.18
        fake = torch.where(rand() > 0.5, im.roll(1, 0), im + shift)
        z = im + mask * (fake - im)
        out = net(z)
        loss = F.binary_cross_entropy_with_logits(
            out, F.avg_pool2d(mask, 4), pos_weight=torch.tensor(5.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def score(net, x, count):
    views = []
    for flip in [False, True]:
        for k in range(4):
            turned = torch.rot90(x.flip(-1) if flip else x, k, (-2, -1))
            pred = (
                torch.cat([net(a) for a in turned.split(64)])
                .numpy()
                .reshape(-1, count, 20, 20)
            )
            restored = np.rot90(pred, -k, (-2, -1))
            views.append(restored[..., ::-1] if flip else restored)
    return np.stack(views).mean(0)


def outline(z, pts, radius, shape):
    obj, y, x = np.unravel_index(z.argmax(), z.shape)
    region = (z[obj] > 0).astype("B")
    if not region[y, x]:
        return None
    _, lab = cv.connectedComponents(region)
    d = (2 * round(radius) + 1) / 20
    u, v = pts[obj, :2] - 9.5 * d
    frame = np.array([[d, 0, u], [0, d, v]], "f")
    selected = (lab == lab[y, x]).astype("f")
    mask = cv.warpAffine(selected, frame, shape[::-1]) >= 0.5
    if not mask.any():
        # A single cell midway between image pixels can vanish under interpolation.
        mask = cv.warpAffine(selected, frame, shape[::-1], flags=cv.INTER_NEAREST) > 0
    return mask if mask.any() else None


def inspect(root, paths, areas, seed):
    changes = {}
    for bank, held, selected, radius, shape in items.samples(root, paths, areas, crop):
        count = bank.shape[1]
        x = encode(bank)
        net = fit(x, seed)
        train_limit = score(net, x, count).max()
        fields = score(
            net, encode(np.stack(held + [v[1] for v in selected.values()])), count
        )
        limit = fields[: len(held)].max()
        for i, z in zip(selected, fields[len(held) :], strict=True):
            if z.max() <= limit:
                continue
            mask = outline(z, selected[i][0], radius, shape)
            if mask is None:
                continue
            changes[i, 0] = changes.get((i, 0), False) | mask
            if z.max() > train_limit:
                changes[i, 1] = changes.get((i, 1), False) | mask
    for i in range(len(paths)):
        yield changes.get((i, 0)), changes.get((i, 1))
