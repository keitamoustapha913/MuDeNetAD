"""Learn local surface alterations by blending synthetic coatings into normal crops."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

SIDE = 17


def channels(image):
    b, g, r = cv.split(cv.blur(image, (3, 3))[::3, ::3].astype("f"))
    return np.stack((g / 80 - 1, (r - g) / 12, (b - g) / 12))


def appearance(image):
    _, g, r = cv.split(image.astype("f"))
    detail = abs(g - cv.blur(g, (5, 5)))
    return cv.blur(cv.merge([g, r - g, detail]), (7, 7))[::3, ::3]


def samples(images):
    crops = []
    radius = SIDE // 2
    for image in images:
        a = channels(image)
        y, x = np.where(a[0, radius:-radius, radius:-radius] > 0.5)
        if not len(y):
            continue
        indices = np.linspace(0, len(y) - 1, 80).astype(int)
        crops.extend(
            a[:, i : i + SIDE, j : j + SIDE]
            for i, j in zip(y[indices], x[indices], strict=True)
        )
    return torch.from_numpy(np.stack(crops)) if crops else None


@torch.random.fork_rng(devices=[])
def train(data, seed, steps=800):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(3, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 16, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(16, 1, 1),
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
    y, x = torch.meshgrid(torch.arange(SIDE), torch.arange(SIDE), indexing="ij")
    for _ in range(steps):
        batch = data[torch.randint(len(data), (64,))]
        center = torch.rand(2, 64, 1, 1) * 8 + 4
        mask = (y - center[0]) ** 2 + (x - center[1]) ** 2 < (
            torch.rand(64, 1, 1) * 4 + 2
        ) ** 2
        coating = torch.randn(64, 3, 1, 1)
        coating[:, 0] = torch.rand(64, 1, 1) * 1.2 + 1.0
        alpha = 0.35 + 0.55 * torch.rand(64, 1, 1, 1)
        # Keep half the crops intact and ignore predictions lacking full context.
        mask[32:] = False
        mixed = batch + alpha * (coating - batch) * mask[:, None]
        pred = net(mixed)[:, 0, 4:-4, 4:-4]
        loss = nn.functional.binary_cross_entropy_with_logits(
            pred, mask[:, 4:-4, 4:-4].float()
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net.eval()


@torch.no_grad()
def score(net, image):
    z = net(torch.from_numpy(channels(image)[None]))[0, 0].numpy()
    return cv.blur(z.clip(-10, 10), (5, 5))


def candidate(z, features, limits):
    low, high, warm = limits
    count, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(z > -2))
    best = 0
    region = None
    for k in range(1, count):
        if stats[k, 4] < 8:
            continue
        m = labels == k
        light, color, detail = features[m].mean(0)
        if not low <= detail <= high or color < warm or light < 140:
            continue
        weight = (z[m] + 2).sum()
        if weight > best:
            best, region = weight, m if max(stats[k, 2:4]) <= SIDE else None
    # Do not replace a broad surface change with a weaker fragment.
    return (best, region) if region is not None else (0, None)


def fit(images, validation, seeds=(42, 7)):
    patches = np.concatenate([appearance(im)[::3, ::3].reshape(-1, 3) for im in images])
    bright = patches[patches[:, 0] > 140]
    if len(bright) < 100 or not len(validation):
        return None
    data = samples(images)
    if data is None:
        return None
    limits = (*np.percentile(bright[:, 2], [15, 60]), np.percentile(bright[:, 1], 90))
    models = []
    for seed in seeds:
        net = train(data, seed)
        peak = max(
            candidate(score(net, im), appearance(im), limits)[0] for im in validation
        )
        models.append((net, limits, max(2 * peak, 16)))
    return models


def propose(model, image, previous_area):
    if previous_area > 0.03 * np.prod(image.shape[:2]):
        return None
    net, limits, threshold = model
    weight, m = candidate(score(net, image), appearance(image), limits)
    if weight <= threshold:
        return None
    h, w = image.shape[:2]
    region = cv.resize(m.astype("B"), None, fx=3, fy=3, interpolation=cv.INTER_NEAREST)[
        :h, :w
    ]
    return cv.dilate(region, np.ones((5, 5), "B")) > 0
