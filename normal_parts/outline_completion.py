"""Reconstruct foreground erased by simulated occlusions in normal photographs."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def gray(image):
    return cv.medianBlur(cv.cvtColor(image, cv.COLOR_BGR2GRAY), 5)


def border(image):
    return np.concatenate(
        [a.ravel() for a in (image[:4], image[-4:], image[:, :4], image[:, -4:])]
    )


def reduce_field(field):
    return cv.resize(
        np.float32(field), None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA
    )


def train_completion(x, seed, steps):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    layers = []
    for i, d in enumerate([1, 1, 2, 4, 8, 4, 2, 1]):
        layers.extend(
            [
                nn.Conv2d(8 if i else 1, 8, 3, dilation=d, padding=d, bias=False),
                nn.BatchNorm2d(8),
                nn.SiLU(),
            ]
        )
    net = nn.Sequential(*layers, nn.Conv2d(8, 1, 1)).to(
        memory_format=torch.channels_last
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for i in range(steps):
        if i == 4 * steps // 5:
            opt.param_groups[0]["lr"] = 0.0007
        y = x[torch.randint(len(x), (5,))]
        masks = np.ones(y.shape, "f")
        for m in masks:
            for _ in range(5):
                c = rng.integers([0, 0], y.shape[-2:][::-1])
                pts = c + rng.integers(-1, 2, size=(6, 2)) * rng.integers(2, 19, (6, 2))
                cv.fillConvexPoly(m[0], cv.convexHull(np.int32(pts)), 0)
        inp = y * torch.from_numpy(masks)
        loss = F.binary_cross_entropy_with_logits(net(inp), y, reduction="none")
        loss = (loss * (1 + 6 * (y - inp))).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def gaps(observed, probability):
    """Score each missing region by evidence away from the uncertain edge."""
    hit = (probability > 0.5) & ~observed
    n, labels = cv.connectedComponents(np.uint8(hit))
    density = cv.boxFilter(np.float32(hit), -1, (9, 9))
    weights = density**4 * probability
    scores = np.bincount(labels.ravel(), weights=weights.ravel(), minlength=n)
    scores[0] = 0
    return labels, scores


@dataclass
class OutlineCompletion:
    threshold: float
    prior: np.ndarray
    net: nn.Module
    limits: dict

    @classmethod
    def learn(cls, train, val, seed, *, steps=600):
        if not len(train) or not len(val) or min(train.shape[1:3]) < 32:
            return None
        threshold = float(
            np.quantile(np.concatenate([border(gray(im)) for im in train]), 0.997)
        )
        x = torch.tensor(
            np.stack([reduce_field(gray(im) > threshold) for im in train])
        )[:, None]
        if not 0.1 < x.mean().item() < 0.95:
            return None
        with torch.random.fork_rng(devices=[]):
            net = train_completion(x, seed, steps)
        model = cls(threshold, x.mean((0, 1)).numpy(), net, {})
        for images, split in [(val, "validation"), (train, "train")]:
            for im in images:
                for name, (_, scores) in model.fields(im).items():
                    key = (name, split)
                    model.limits[key] = max(
                        model.limits.get(key, 0), float(scores.max())
                    )
        return model

    @torch.no_grad()
    def fields(self, image):
        observed = gray(image) > self.threshold
        x = torch.tensor(reduce_field(observed))[None, None]
        pred = self.net(x)[0, 0].sigmoid().numpy()
        return {
            key: gaps(observed, cv.resize(p, image.shape[1::-1]))
            for key, p in [("fixed", self.prior), ("learned", pred)]
        }

    def masks(self, image):
        result = {}
        for name, (labels, scores) in self.fields(image).items():
            limit = self.limits[name, "validation"]
            result[name] = scores[labels] > limit
            if name == "learned":
                result["guarded"] = scores[labels] > max(
                    limit, self.limits[name, "train"]
                )
        return result
