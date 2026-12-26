"""Learn the appearance of consistently separated foreground components."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .endpoint_surface import patch
from .linked import rectangle, supports


def discover(train):
    sample = train[:: max(1, len(train) // 24)]
    level = int(
        np.percentile([cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in sample], 35)
    )
    radius = max(1, round(min(train.shape[1:3]) / 16))
    counts = [len(supports(im, level, radius)) for im in sample]
    if min(counts) < 2 or min(counts) != max(counts):
        return None
    return level, radius, counts[0]


def views(image, boxes):
    return (
        torch.tensor(
            np.stack(
                [
                    cv.resize(
                        patch(image, box, 0), (12, 12), interpolation=cv.INTER_AREA
                    )
                    for box in boxes
                ]
            )
        )
        .float()
        .flatten(1)
        / 255
    )


def fit_network(x, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        width = x.size(1)
        net = nn.Sequential(
            nn.Linear(width, 64),
            nn.SiLU(),
            nn.Linear(64, 8),
            nn.Linear(8, 64),
            nn.SiLU(),
            nn.Linear(64, width),
            nn.Sigmoid(),
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(500):
            target = x[torch.randint(len(x), (64,))]
            noisy = target + 0.08 * torch.randn_like(target)
            loss = (net(noisy) - target).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return net.eval()


@dataclass
class IslandAppearance:
    layout: tuple
    network: nn.Module
    examples: torch.Tensor
    limits: dict

    @classmethod
    def learn(cls, train, val, seed):
        layout = discover(train)
        if layout is None:
            return None
        level, radius, count = layout
        rows = []
        for im in train:
            boxes = supports(im, level, radius)
            if len(boxes) == count:
                rows.append(views(im, boxes))
        if len(rows) < 0.98 * len(train):
            return None
        x = torch.cat(rows)
        model = cls(layout, fit_network(x, seed), x, {})
        scores = []
        for im in val:
            boxes = supports(im, level, radius)
            if len(boxes) != count:
                return None
            scores.append(model.errors(views(im, boxes)))
        maxima = np.concatenate(scores).max(0)
        model.limits = dict(
            zip(("network", "nearest"), map(float, maxima), strict=True)
        )
        return model

    @torch.no_grad()
    def errors(self, x):
        residual = (self.network(x) - x).square().mean(1)
        nearest = torch.cdist(x, self.examples).amin(1).square() / x.size(1)
        return torch.stack((residual, nearest), 1).numpy()

    def masks(self, image):
        level, radius, count = self.layout
        boxes = supports(image, level, radius)
        if len(boxes) != count:
            return {}
        errors = self.errors(views(image, boxes))
        result = {}
        for factor in (1, 1.5, 2):
            flags = errors > factor * np.array(list(self.limits.values()))
            for name, active in zip(
                ("network", "nearest", "both"), (*flags.T, flags.all(1)), strict=True
            ):
                if active.any():
                    mask = np.zeros(image.shape[:2], np.uint8)
                    for box in boxes[active]:
                        rectangle(mask, box, 1)
                    result[f"{name}_{factor}"] = mask > 0
        return result


@dataclass
class IslandInspector:
    prior: object
    appearance: IslandAppearance | None

    @classmethod
    def learn(cls, train, val, seed):
        from .color_majority import MajorityInspector

        return cls(
            MajorityInspector.learn(train, val, seed),
            IslandAppearance.learn(train, val, seed),
        )

    @property
    def route(self):
        return self.prior.route

    def predict(self, image):
        if self.appearance is not None:
            mask = self.appearance.masks(image).get("nearest_1")
            if mask is not None:
                return mask
        return self.prior.predict(image)
