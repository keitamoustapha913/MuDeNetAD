"""Learn partial component damage by covering healthy candidates with local negatives."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import site_correspond as sets
from .site_mobile_material import crops, rescore, scan


def broad_warning(model, prior):
    """An inventory warning larger than one full crop per expected part."""
    side = 3 * (len(model.pattern) // 3)
    return prior.sum() > model.population.count * side**2


def candidates(model, images):
    raw = np.stack([scan(im, model.pattern) for im in images])
    rows = rescore(model.detector, crops(images, raw, model.pattern), raw)
    return rows, crops(images, rows, model.pattern)


def simulate(foreground, background, n):
    def pick(bank):
        return sets.views(bank[torch.randint(len(bank), (n,))])

    u, v = pick(foreground), pick(background)
    p = torch.arange(24) - 11.5
    position = torch.rand(n, 2, 1, 1) * 18 - 9
    distance = (p[None, None, :, None] - position[:, 0:1]) ** 2 + (
        p[None, None, None, :] - position[:, 1:2]
    ) ** 2
    alpha = torch.sigmoid(((torch.rand(n, 1, 1, 1) * 7 + 3) ** 2 - distance) / 3)
    mixed = u * (1 - alpha) + v * alpha
    return sets.normalize(torch.cat((u, v, mixed))), alpha


def fit(x, k, seed, *, segment):
    foreground = torch.from_numpy(x[:, :k]).reshape(-1, 1, 24, 24)
    background = torch.from_numpy(x[:, k:]).reshape(-1, 1, 24, 24)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if segment:
            net = nn.Sequential(
                nn.Conv2d(1, 12, 5, 2, 2),
                nn.SiLU(),
                nn.Conv2d(12, 24, 3, 2, 1),
                nn.SiLU(),
                nn.Conv2d(24, 32, 3, 1, 1),
                nn.SiLU(),
                nn.Conv2d(32, 32, 3, 1, 1),
                nn.SiLU(),
                nn.Conv2d(32, 16, 3, 1, 1),
                nn.PixelShuffle(4),
            )
        else:
            net = nn.Sequential(
                nn.Conv2d(1, 12, 5, 2),
                nn.SiLU(),
                nn.Conv2d(12, 24, 3, 2),
                nn.SiLU(),
                nn.Flatten(),
                nn.Linear(384, 48),
                nn.SiLU(),
                nn.Linear(48, 3),
            )
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.004 if segment else 0.003)
        for _ in range(550 if segment else 500):
            data, alpha = simulate(foreground, background, 32 if segment else 48)
            logits = net(data)
            if segment:
                empty = torch.zeros_like(alpha)
                loss = F.binary_cross_entropy_with_logits(
                    logits,
                    torch.cat((empty, empty, alpha)),
                    pos_weight=torch.tensor(3.0),
                )
            else:
                loss = F.cross_entropy(
                    logits, torch.arange(3).repeat_interleave(len(alpha))
                )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return net.eval()


@torch.no_grad()
def scores(classifier, decoder, x):
    data = torch.from_numpy(x).reshape(-1, 1, 24, 24)
    values = sets.normalize(data)
    logits = classifier(values)
    margin = logits[:, 2] - logits[:, :2].max(1).values
    masks = decoder(values).sigmoid().numpy()
    return margin.numpy().reshape(x.shape[:2]), masks.reshape(x.shape)


def project(shape, point, side, patch):
    x, y = map(int, point)
    left, top = x - side // 2, y - side // 2
    result = np.zeros(shape, bool)
    result[top : top + side, left : left + side] = cv.resize(patch, (side, side)) > 0.5
    return result


@dataclass
class PartialComponent:
    classifier: nn.Module
    decoder: nn.Module
    confidence: float
    margin: float
    area: float

    @classmethod
    def learn(cls, model, train, validation, seed):
        k = model.population.count
        _, x = candidates(model, train)
        if k >= x.shape[1]:
            return None
        rows, v = candidates(model, validation)
        classifier = fit(x, k, seed, segment=False)
        decoder = fit(x, k, seed, segment=True)
        margin, masks = scores(classifier, decoder, v[:, :k])
        return cls(
            classifier,
            decoder,
            float(np.percentile(rows[:, :k, 0], 10)),
            float(margin.max()),
            float(masks.mean((2, 3)).max()),
        )

    def predict(self, model, image, prior):
        rows, x = candidates(model, [image])
        k = model.population.count
        margin, masks = scores(self.classifier, self.decoder, x[:, :k])
        area = masks[0].mean((1, 2))
        keep = (
            (margin[0] > self.margin)
            & (area > self.area)
            & (rows[0, :k, 0] < self.confidence)
        )
        if not keep.any():
            return prior
        idx = int(np.argmax(np.where(keep, area, -1)))
        mask = project(
            prior.shape, rows[0, idx, 1:], 3 * (len(model.pattern) // 3), masks[0, idx]
        )
        return mask if mask.any() else prior
