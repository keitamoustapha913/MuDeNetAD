"""Learn local outlines around dark candidate centers from healthy patches."""

from functools import partial

import cv2 as cv
import numpy as np
import torch
from torch import nn

PRIMARY = (42, 7, 13, 31)
REPEAT = (17, 23, 37, 53)
Y, X = np.mgrid[-20:21, -20:21].astype("f")
DIST = np.hypot(X, Y)


def simulated(cubes, seed, repeats=2):
    rng = np.random.default_rng(seed)
    for im in cubes:
        for _ in range(repeats):
            x, y = rng.integers(20, 76, 2)
            patch = im[y - 20 : y + 21, x - 20 : x + 21].astype("f")
            a = rng.uniform(4, 14)
            b = a * rng.uniform(0.65, 1.05)
            theta = rng.uniform(0, 2 * np.pi)
            u, v = rng.uniform(-0.7, 0.7, 2)
            c, s = np.cos(theta), np.sin(theta)
            r = np.hypot((c * X - s * Y) / a - u, (c * Y + s * X) / b - v)
            weight = np.clip((1 - r) * rng.uniform(1, 6) + 0.25, 0, 1)
            weight = cv.GaussianBlur(weight, (7, 7), rng.uniform(0.4, 1.5))
            delta = rng.uniform(0.12, 0.75)
            channels = rng.uniform(0.25, 1.3, 3)
            patch *= 1 - weight[:, :, None] * np.minimum(delta * channels, 0.9)
            center = np.exp(-(DIST**2) / (2 * rng.uniform(1, 5) ** 2))
            patch *= 1 - center[:, :, None] * rng.uniform(0.1, 0.55)
            yield patch, r < 1


def encode(patch):
    gray = cv.cvtColor(patch.astype("f"), cv.COLOR_BGR2GRAY)
    mean = gray.mean() + 1
    local = cv.blur(gray, (21, 21))
    p = patch.astype("f")
    z = (p - cv.blur(p, (25, 25))) / (p.mean((0, 1)) + 10)
    return np.stack(
        [
            gray / mean - 1,
            (gray - local) / mean,
            (gray - gray[20, 20]) / mean,
            DIST / 10,
            *z.transpose(2, 0, 1),
        ]
    ).astype("f")


def fit(cubes, seed, steps=650):
    data = list(simulated(cubes, seed))
    x = torch.from_numpy(np.stack([encode(im) for im, _ in data])).contiguous(
        memory_format=torch.channels_last
    )
    y = torch.from_numpy(np.stack([t for _, t in data])).float()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        layers = []
        for i, d in enumerate([1, 2, 4, 2, 1]):
            layers.extend(
                [
                    nn.Conv2d(
                        7 if i == 0 else 8, 8, 3, dilation=d, padding=d, bias=False
                    ),
                    nn.BatchNorm2d(8),
                    nn.SiLU(),
                ]
            )
        net = nn.Sequential(*layers, nn.Conv2d(8, 1, 1)).to(
            memory_format=torch.channels_last
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            k = torch.randint(len(y), (12,))
            z = net(x[k].contiguous(memory_format=torch.channels_last))[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(z, y[k])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def field(net, patch):
    return net(torch.from_numpy(encode(patch))[None])[0, 0].numpy()


def project(mask, xy, p, radius, shape):
    scale = radius / 48
    u, v = p[:2] + (np.array(xy) - 47.5 - 20) * scale
    mat = np.float32([[scale, 0, u], [0, scale, v]])
    return cv.warpAffine(np.float32(mask), mat, shape[::-1]) > 0.5


def outline(crop, xy, p, radius, shape, nets):
    patch = cv.getRectSubPix(crop, (41, 41), xy)
    score = np.mean([field(net, patch) for net in nets], axis=0)
    return project(score > 0, xy, p, radius, shape)


def learn(train, val, seed, pair_net):
    """Learn a mask for the component type selected from these healthy images."""
    from .site_film import views
    from .site_valley import learn as learn_pairs

    review = learn_pairs(train, val, seed, pair_net)
    if review is None:
        return None
    _, cubes = views(review.inspector.model, train)
    nets = [fit(cubes.reshape(-1, 96, 96, 3), s) for s in PRIMARY]
    review.inspector.segment = partial(outline, nets=nets)
    return review
