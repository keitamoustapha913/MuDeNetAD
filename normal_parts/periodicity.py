"""Recognize recurring object texture independently of proposal rank."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .texture import spectrum


class PeriodNet(nn.Module):
    """Learn which repetition frequencies distinguish a normal part."""

    def __init__(self, size):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(size, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).flatten()

    @staticmethod
    def features(crops):
        # Exclude gradual changes in illumination, as in texture.frequencies.
        return torch.tensor(spectrum(crops)[:, 12:], dtype=torch.float32)

    @classmethod
    def fit(cls, crops, seed):
        torch.manual_seed(seed)
        x = cls.features(crops)
        model = cls(x.size(1))
        opt = torch.optim.AdamW(model.parameters(), lr=0.007)
        position = torch.arange(x.size(1))[None, :]
        target = torch.arange(256).lt(128).float()
        for _ in range(300):
            real = x[torch.randint(len(x), (128,))]
            shift = torch.randint(5, x.size(1) - 4, (128, 1))
            # Shift frequencies while preserving energy. Include low-energy
            # examples so that smooth surfaces are also treated as negatives.
            other = real.gather(1, (position + shift) % x.size(1))
            other[:32] *= torch.rand(32, 1) * 0.25
            logits = model(torch.cat([real, other]))
            loss = nn.functional.binary_cross_entropy_with_logits(logits, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model.eval()

    @torch.no_grad()
    def weakest(self, crops):
        return self(self.features(crops)).min().item()


def footprint(template, line, radius, shape):
    """Place the normal silhouette at the pose of an observed object."""
    level, _ = cv.threshold(template, 0, 255, cv.THRESH_OTSU)
    background = np.median(template[[0, -1]])
    mask = np.uint8(template > (background + level) / 2)
    # Ignore isolated bright neighbors in the median template.
    _, labels = cv.connectedComponents(mask)
    cy, cx = np.array(mask.shape) // 2
    if not labels[cy, cx]:
        return np.zeros(shape, bool)
    mask = np.uint8(labels == labels[cy, cx])
    # The pose search samples four pixels per radius. Include half a
    # search pixel of uncertainty when lifting the template to full size.
    margin = round(radius / 8)
    mask = cv.dilate(
        mask, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * margin + 1,) * 2)
    )
    delta = line[4:] - line[2:4]
    axis = delta / np.linalg.norm(delta)
    basis = np.column_stack([axis, axis[::-1] * [-1, 1]])
    offset = line[2:4] + radius / 10 - basis @ np.array([radius, cy])
    transform = np.column_stack([basis, offset])
    return cv.warpAffine(mask, transform, shape[::-1], flags=cv.INTER_NEAREST) > 0
