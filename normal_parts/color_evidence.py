"""Refine small surface alerts using a color model fitted to normal photographs."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def inputs(x):
    blue, green, red = x.unbind(-1)
    return torch.stack(
        [x.mean(-1) / 128 - 1, (green - blue) / 24, (red - green) / 24], -1
    )


def fit(images, seed, steps=900):
    """Distinguish observed local colors from random channel perturbations."""
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(3, 40), nn.SiLU(), nn.Linear(40, 40), nn.SiLU(), nn.Linear(40, 1)
    )
    data = torch.from_numpy(np.stack([cv.blur(im, (5, 5)) for im in images])).reshape(
        -1, 3
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.007)
    for _ in range(steps):
        x = data[torch.randint(len(data), (1024,))].float()
        delta = torch.randn_like(x) * torch.rand((len(x), 1)) * 60
        z = torch.cat([x, (x + delta).clamp(0, 255)])
        pred = net(inputs(z)).reshape(2, -1)
        loss = F.softplus(pred[0]).mean() + F.softplus(-pred[1]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def select(mask, scores, fraction):
    """Require agreement with the alert before replacing its outline."""
    if not mask.any():
        return mask
    peak = np.percentile(scores[mask], 98)
    if peak < 10 or np.mean(scores[mask] > 1) < 0.5:
        return mask
    # Require stronger color evidence to add a pixel than to retain one.
    threshold = max(1, fraction * peak) * np.where(mask, 0.85, 1.0)
    count, labels = cv.connectedComponents(np.uint8(scores > threshold))
    keep = np.bincount(labels[mask], minlength=count) > 10
    keep[0] = False
    candidate = keep[labels]
    if not 0.25 * mask.sum() <= candidate.sum() <= 3 * mask.sum():
        return mask
    return candidate


class ColorEvidence:
    events = ("unusual_color", "zone_damage", "zone_detail", "zone_mark")

    @classmethod
    def learn(cls, images, boxes, seed):
        if not len(images) or not len(boxes):
            return None
        self = cls()
        # Limit the adjustment to local changes on the scale of a filter strip
        # across one typical discovered region.
        self.maximum = 5 * np.sqrt(np.median([w * h for _, _, w, h in boxes]))
        span = np.ptp(images[::5, ::6, ::6].astype("f"), -1)
        # A wider normal color range calls for a larger fraction of the peak.
        self.fraction = float(np.percentile(span, 99.5) / (4 * 255))
        self.net = fit(images, seed)
        return self

    @torch.no_grad()
    def refine(self, image, mask, events):
        if (
            len(events) != 1
            or events[0] not in self.events
            or mask.sum() > self.maximum
        ):
            return mask
        x = torch.from_numpy(cv.blur(image, (5, 5))).float()
        scores = self.net(inputs(x))[:, :, 0].numpy()
        return select(mask, scores, self.fraction)
