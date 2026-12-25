"""Estimate possible locations for a missing, freely moving part."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def gradient(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    # Integer-valued Sobel responses keep squared sums exact in float32.
    # OpenCV magnitude can round differently depending on buffer alignment.
    dx = cv.Sobel(gray, -1, 1, 0)
    dy = cv.Sobel(gray, -1, 0, 1)
    return np.sqrt(dx * dx + dy * dy)


def channels(image):
    size = (image.shape[1] // 4, image.shape[0] // 4)
    planes = np.dstack([image.astype("f") / 128 - 1, gradient(image) / 100])
    return cv.resize(planes, size, interpolation=cv.INTER_AREA)


def filled(mask, width):
    kernel = np.ones((width, width), "uint8")
    closed = cv.morphologyEx(np.uint8(mask), cv.MORPH_CLOSE, kernel)
    contours = cv.findContours(closed, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    cv.drawContours(closed, contours, -1, 1, -1)
    return closed > 0


def block(inputs, dilation=1):
    return nn.Sequential(
        nn.Conv2d(inputs, 16, 3, padding=dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(16),
        nn.SiLU(),
    )


class FreeSpace(nn.Module):
    """Learn a movement area and occupied material jointly from noisy normal masks."""

    def __init__(self, threshold, width):
        super().__init__()
        self.threshold = threshold
        self.width = width
        self.net = nn.Sequential(
            block(4),
            block(16),
            block(16, 2),
            block(16, 4),
            block(16, 2),
            block(16),
            nn.Conv2d(16, 2, 1),
        ).to(memory_format=torch.channels_last)

    def forward(self, x):
        return self.net(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)

    def occupied_target(self, image):
        return filled(gradient(image) > self.threshold, self.width)

    @classmethod
    def learn(cls, images, mobile, seed, *, steps=400):
        if not mobile.region.any() or min(mobile.region.shape) < 8:
            return None
        edges = np.concatenate(
            [gradient(im)[mobile.region][::32].astype("uint16") for im in images[::5]]
        )
        threshold = cv.threshold(edges, 0, 1, cv.THRESH_OTSU)[0]
        if threshold <= 0:
            return None
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = cls(threshold, round(0.4 * mobile.radius) | 1)
            x = torch.tensor(np.stack([channels(im) for im in images]))
            h, w = x.shape[1:3]

            def targets(image):
                pair = np.dstack([mobile.region, model.occupied_target(image)])
                return cv.resize(pair.astype("f"), (w, h), interpolation=cv.INTER_AREA)

            y = torch.tensor(np.stack([targets(im) for im in images]))
            opt = torch.optim.AdamW(model.parameters(), lr=0.004)
            size = min(48, h - 1, w - 1)
            for i in range(steps):
                if i == steps * 4 // 5:
                    opt.param_groups[0]["lr"] = 0.001
                idx = torch.randint(len(x), (8, 1, 1))
                v = (
                    torch.randint(h - size + 1, (8, 1, 1))
                    + torch.arange(size)[None, :, None]
                )
                u = (
                    torch.randint(w - size + 1, (8, 1, 1))
                    + torch.arange(size)[None, None, :]
                )
                batch, target = x[idx, v, u], y[idx, v, u]
                if i % 2:
                    batch, target = batch.flip(1), target.flip(1)
                if i % 4 < 2:
                    batch, target = batch.flip(2), target.flip(2)
                loss = F.binary_cross_entropy_with_logits(model(batch), target)
                opt.zero_grad()
                loss.backward()
                opt.step()
        return model.eval()

    @torch.no_grad()
    def fields(self, image):
        scores = self(torch.from_numpy(channels(image)[None]))[0].numpy()
        return cv.resize(scores, image.shape[1::-1]).transpose(2, 0, 1)

    def predict(self, image, mobile=None):
        """Use only the two learned outputs unless a boundary prior is supplied."""
        inside, occupied = self.fields(image)
        if mobile is None:
            return (inside > 0) & (occupied <= np.log(2))
        # The coarse movement area is reliable away from its uncertain boundary.
        radius = max(1, round(0.3 * mobile.radius))
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        band = cv.morphologyEx(np.uint8(mobile.region), cv.MORPH_GRADIENT, kernel)
        area = np.where(band > 0, inside > 0, mobile.region)
        return area & (occupied <= np.log(2))

    def background_limit(self, validation):
        """Estimate how much contrast is common in unoccupied normal regions."""
        samples = []
        for image in validation:
            inside, occupied = self.fields(image)
            empty = (inside > 0) & (occupied < 0)
            if empty.any():
                samples.append(gradient(image)[empty][::32])
        return float(np.percentile(np.concatenate(samples), 90)) if samples else None

    def refine_outline(self, image, mask, limit):
        """Allow nearby empty space to enter a proposal without crossing edges."""
        inside, occupied = self.fields(image)
        allowed = (inside > 0) & (occupied < 0) & (gradient(image) < limit)
        exterior = np.uint8(allowed & ~mask)
        # Limit the reach to the closing width used for the normal targets.
        for _ in range(self.width):
            exterior = cv.dilate(exterior, None) * allowed
        refined = mask & (exterior == 0)
        return refined if refined.any() else mask
