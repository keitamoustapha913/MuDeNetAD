"""Look for lost surface detail relative to each moving part's own contrast."""

import numpy as np
import torch
from torch.nn.functional import max_pool2d

from .shared_mobile_damage import local, predict, train
from .shared_mobile_templates import crops


def scale(values, quantile, level):
    peak = np.quantile(values, quantile, axis=(-2, -1), keepdims=True)
    return values.astype("f") * level / np.maximum(peak, 1)


def detail(patches):
    a = torch.tensor(patches, dtype=torch.float32)
    span = max_pool2d(a, 3, 1, 1) + max_pool2d(-a, 3, 1, 1)
    return scale(span.numpy(), 0.9, 200)


def missing(patches, points, n, k):
    contrast = detail(patches[:, :k])
    expected = np.quantile(contrast[:n], 0.1, axis=(0, 1))
    # A weak background match can be smooth even when no object is present.
    floor = np.quantile(points[:n, k, 2], 0.99)
    reliable = points[:, :k, 2] >= floor
    return (expected > 25) & (contrast < expected - 15) & reliable[:, :, None, None]


def calibrate(masks, start):
    areas = masks.sum((2, 3))
    return areas > areas[:start].max()


def checks(search, images, n, m, seed):
    points, _ = search.observe(images)
    patches = crops(images, points, len(search.template) // 2)
    k = search.count
    gaps = missing(patches, points, n, k)
    scaled = scale(patches, 0.95, 220).clip(0, 255).astype("B")
    net = train(scaled[:n], k, seed)
    _, learned = predict(net, scaled[:, :k])
    start = n + m
    visible = calibrate(gaps, start)
    strong = calibrate(learned, start)
    for i in range(start, len(images)):

        def draw(active, mask, i=i):
            return local(images[i].shape, points[i, :k], active, mask, 0)

        yield (
            draw(strong[i], learned[i]),
            draw(visible[i], gaps[i]),
            draw(visible[i] | strong[i], learned[i] | gaps[i]),
        )


def variants(prior, brightness, texture, both):
    return {
        "prior": prior,
        "brightness": brightness if brightness.any() else prior,
        "texture": texture if texture.any() else prior,
        "both": both if both.any() else prior,
        "retain": prior | both
        if (prior & both).any() and prior.sum() <= 4 * both.sum()
        else (both if both.any() else prior),
    }
