"""Distinguish an inserted fragment from a second intact component."""

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .discontinuity import SurfaceNet
from .zone_context import augment
from .zone_surface import components, views, windows


def pair(body, rng, foreign):
    row = body[rng.integers(len(body))]
    if foreign:
        return augment(row, 10, rng)
    image, _, mask, center = row
    donor, _, part, origin = body[rng.integers(len(body))]
    for _ in range(10):
        shift = rng.uniform(27, 85, 2) - origin
        if np.linalg.norm(origin + shift - center) > 24:
            break
    mat = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
    alpha = cv.warpAffine(part.astype("f"), mat, (112, 112))[..., None]
    copy = cv.warpAffine(donor, mat, (112, 112))
    return np.uint8(image * (1 - alpha) + copy * alpha), np.zeros(mask.shape, "f")


def fit(body, seed, steps=500):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = SurfaceNet().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for step in range(steps):
        if step == int(steps * 0.8):
            opt.param_groups[0]["lr"] = 0.0006
        batch = [pair(body, rng, i % 2) for i in range(12)]
        x, y = map(np.stack, zip(*batch))
        pred = net(torch.from_numpy(x))
        loss = F.binary_cross_entropy_with_logits(
            pred, F.avg_pool2d(torch.from_numpy(y), 2), pos_weight=torch.tensor(3.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


class ZoneIdentity:
    @classmethod
    def learn(cls, train, boxes, seed):
        self = cls()
        self.regions = windows(boxes, train[0].shape[:2])
        body, _ = components(train[::3], self.regions)
        if len(body) < 16:
            return None
        sample = train[:: max(1, len(train) // 62)]
        self.background = np.uint8(np.median(sample, axis=0))
        residuals = np.stack([cv.absdiff(im, self.background).max(2) for im in sample])
        self.threshold = float(np.quantile(residuals, 0.8))
        self.typical = (
            float(np.median([m.sum() for _, _, m, _ in body]))
            * (self.regions[0][2] / 112) ** 2
        )
        self.model = fit(body, seed)
        return self

    @torch.no_grad()
    def response(self, image):
        values = self.model(torch.from_numpy(views(image, self.regions))).numpy()
        index = np.maximum(values, 0).sum((1, 2)).argmax()
        x, y, n = self.regions[index]
        mask = np.zeros(image.shape[:2], "f")
        mask[y : y + n, x : x + n] = cv.resize(values[index], (n, n))
        return mask

    def refine(self, image, mask, single):
        typical = self.typical
        # Split touching components at narrow bridges. Only replace the
        # inventory alert if the learned insertion covers a substantial core.
        evidence = (self.response(image) > 0) & mask if single else None
        if single and evidence.sum() > 0.2 * typical:
            width = round(0.4 * np.sqrt(typical)) | 1
            opened = cv.morphologyEx(
                np.uint8(mask),
                cv.MORPH_OPEN,
                cv.getStructuringElement(cv.MORPH_ELLIPSE, (width, width)),
            )
            count, labels, stats, _ = cv.connectedComponentsWithStats(opened)
            if count > 2:
                overlap = np.bincount(labels[evidence], minlength=count)
                idx = 1 + overlap[1:].argmax()
                if (
                    overlap[idx] > 0.75 * evidence.sum()
                    and 0.5 * typical < stats[idx, 4] < 1.5 * typical
                ):
                    return labels == idx, True
        # The color-based inventory leaves holes along faint moving edges.
        # Recover only nearby material visibly different from the normal scene.
        radius = max(1, round(np.sqrt(typical) / 16))
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        near = cv.dilate(np.uint8(mask), kernel) > 0
        delta = cv.absdiff(image, self.background).max(2)
        return mask | (near & (delta > self.threshold)), False
