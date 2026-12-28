"""Learn available space from the movement of parts in healthy photos."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import extent_dense, site_enclosure
from .site_mobile_material import crops, rescore, scan


def small(image):
    h, w = image.shape[:2]
    return cv.resize(
        image, (max(1, w // 4), max(1, h // 4)), interpolation=cv.INTER_AREA
    )


def inputs(images):
    array = np.stack([small(im) for im in images])
    return torch.from_numpy(array).float().permute(0, 3, 1, 2) / 64 - 1


def partial(region, distance):
    """Leave uncertain pixels near the edge out of the membership loss."""
    gap = cv.distanceTransform((~region).astype("B"), cv.DIST_L2, 5)
    return np.where(region, 1, np.where(gap <= distance, -1, 0)).astype("f")


def labels(images, compact, span):
    pattern, pop = compact.pattern, compact.population
    raw = np.stack([scan(im, pattern) for im in images])
    peaks = rescore(compact.detector, crops(images, raw, pattern), raw)
    masks = []
    for image, row in zip(images, peaks, strict=True):
        record = extent_dense.observe(image, span.dense)
        taken = site_enclosure.occupied(image.shape[:2], pop, row, record, span)
        masks.append(small(taken.astype("f")))
    return np.stack(masks)


def fit(images, region, taken, seed, steps=350):
    x = inputs(images)
    target = cv.resize(region, taken.shape[1:][::-1], interpolation=cv.INTER_NEAREST)
    y = torch.from_numpy(np.stack([np.broadcast_to(target, taken.shape), taken], 1))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Conv2d(3, 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 12, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(12, 12, 3, padding=4, dilation=4),
            nn.SiLU(),
            nn.Conv2d(12, 2, 1),
        ).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(model.parameters(), lr=0.006)
        for _ in range(steps):
            ids = torch.randint(len(x), (4,))
            pred = model(x[ids])
            batch = y[ids]
            loss = nn.functional.binary_cross_entropy_with_logits(
                pred, batch.clamp_min(0), reduction="none"
            )
            opt.zero_grad()
            (loss * (batch >= 0)).mean().backward()
            opt.step()
    return model.eval()


@dataclass
class FreeSpace:
    model: nn.Module

    @classmethod
    def learn(cls, images, compact, span, seed):
        region = partial(compact.boundary, 4 * compact.population.radius)
        taken = labels(images, compact, span)
        return cls(fit(images, region, taken, seed))

    @torch.no_grad()
    def predict(self, image):
        logits = self.model(inputs([image]))[0].numpy()
        area, taken = (cv.resize(z, image.shape[1::-1]) > 0 for z in logits)
        return area, area & ~taken
