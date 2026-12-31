"""Learn whether local motion explains most of a panel's normal variation."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def crops(images, center, shape):
    h, w = shape
    return (
        torch.from_numpy(
            np.stack(
                [
                    cv.getRectSubPix(
                        cv.cvtColor(im, cv.COLOR_BGR2GRAY),
                        (w, h),
                        tuple(map(float, center)),
                    )
                    for im in images
                ]
            )
        ).float()[:, None]
        / 255
    )


def translate(x, offset):
    n = len(x)
    mat = torch.eye(2, 3).repeat(n, 1, 1)
    mat[:, :, 2] = offset
    grid = F.affine_grid(mat, x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)


@torch.random.fork_rng(devices=[])
def explain(train, valid, center, ref, seed=42):
    torch.manual_seed(seed)
    h, w = ref.shape
    shape = (2 * h, 2 * w)
    x = crops(train, center, shape)
    y = crops(valid, center, shape)
    target = torch.from_numpy(ref) / 255

    def middle(t):
        return t[:, :, h // 2 : h // 2 + h, w // 2 : w // 2 + w]

    def features(t):
        return F.interpolate(t, (24, 24), mode="area").flatten(1)

    small = F.interpolate(x, (48, 48), mode="area")
    expected = F.interpolate(target[None, None], (24, 24), mode="area")
    a = features(x)
    mu = a.mean(0)
    net = nn.Sequential(
        nn.Linear(a.shape[1], 64), nn.SiLU(), nn.Linear(64, 2), nn.Tanh()
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(250):
        idx = torch.randint(len(x), (16,))
        shifted = translate(small[idx], net(a[idx] - mu) * 0.5)
        loss = (shifted[:, :, 12:36, 12:36] - expected).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        fixed = (middle(y) - middle(x).mean(0)).square().mean()
        offsets = net(features(y) - mu) * 0.5

        def error(delta):
            return float((middle(translate(y, delta)) - target).square().mean())

        return float(fixed), error(offsets), error(offsets.roll(1, 0))


def predictable(fixed, aligned, shuffled):
    """Require motion to explain more error than remains and beat mismatched offsets."""
    return aligned * 2 < fixed and aligned < shuffled
