"""Learn curved defect masks in a local frame from normal surface crops."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

Y, X = np.indices((48, 96), "f") + 0.5
X -= 48
Y -= 24


def frame(center, angle, scale):
    c, s = np.cos(angle) * scale, np.sin(angle) * scale
    return np.float32(
        [
            [c, -s, center[0] - 47.5 * c + 23.5 * s],
            [s, c, center[1] - 47.5 * s - 23.5 * c],
        ]
    )


def sample(image, matrix):
    return cv.warpAffine(
        image,
        matrix,
        (96, 48),
        flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
        borderMode=cv.BORDER_REFLECT,
    )


def edit(a, rng):
    length = rng.uniform(15, 53)
    x = (X + rng.uniform(-0.45, 0.45) * length) / length
    y = (
        Y
        + rng.uniform(-2, 2)
        + X * rng.uniform(-0.10, 0.10)
        + (X / 40) ** 2 * rng.uniform(-12, 12)
    )
    noise = cv.resize(rng.standard_normal((5, 12)).astype("f"), (96, 48))
    d = np.hypot(x, y / rng.uniform(2, 9)) + noise * 0.12
    depth = (1 - np.clip(d, 0, 1) ** 2) ** rng.uniform(0.2, 1.3)
    shade = rng.uniform(0.1, 0.55) * depth
    out = (
        a.astype("f") * (1 - shade[:, :, None])
        + rng.normal(0, 8, 3) * depth[:, :, None]
    )
    return np.uint8(out.clip(0, 255)), np.float32(depth > 0.12)


def features(a):
    v = a.astype("f")
    d = (cv.blur(v, (3, 19)) - v) / 32
    return np.dstack([d, v / 128 - 1, abs(Y) / 12, abs(X) / 32]).astype("f")


def fit(views, seed, steps=300):
    rng = np.random.default_rng(seed)
    x, y = zip(*(edit(v, rng) for v in views), strict=True)
    inputs = torch.from_numpy(np.stack([features(a) for a in x])).permute(0, 3, 1, 2)
    truth = torch.from_numpy(np.stack(y))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(8, 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 8, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(8, 1, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.008)
        for _ in range(steps):
            i = torch.randint(len(y), (8,))
            z = net(inputs[i])[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(z, truth[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def trace(net, image, center, angle, scale):
    matrix = frame(center, angle, scale)
    a = sample(image, matrix)
    z = net(torch.from_numpy(features(a)).permute(2, 0, 1)[None])[0, 0].numpy()
    return cv.warpAffine(z, matrix, image.shape[1::-1], borderValue=-100)
