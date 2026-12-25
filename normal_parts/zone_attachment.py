"""Recover faint attachments on inserted components using intact normal parts."""

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .discontinuity import SurfaceNet
from .zone_surface import components


def examples(body):
    """Split the dominant material from a long, lower-contrast attachment."""
    bank = []
    for im, bg, mask, _ in body:
        contrast = cv.subtract(im, bg).max(2)
        core = mask & (contrast > 150)
        if core.sum() < 100:
            continue
        distance = cv.distanceTransform(np.uint8(~core), cv.DIST_L2, 5)
        tail = mask & (distance > 2)
        if distance[mask].max() >= 24 and tail.sum() >= 60:
            bank.append((im, core, tail))
    return bank


def frames(mask, angle=0):
    """Inspect both ends because the principal axis has no preferred sign."""
    points = np.argwhere(mask)[:, ::-1]
    center = points.mean(0)
    axis = np.linalg.eigh(np.cov(points.T))[1][:, -1]
    axis = cv.getRotationMatrix2D((0, 0), angle, 1)[:, :2] @ axis
    for a in (axis, -axis):
        basis = np.stack([a, [-a[1], a[0]]])
        yield np.column_stack([basis, [-10, 24] - basis @ center])


def pair(row, rng):
    im, core, tail = row
    mask = cv.dilate(np.uint8(tail), np.ones((3, 3), "uint8"))
    for mat in frames(core, rng.normal(0, 5)):
        tile = cv.warpAffine(im, mat, (48, 48))
        target = cv.warpAffine(mask.astype("f"), mat, (48, 48))
        target[:, :9] = 0
        # Hide the body color so the model can transfer to unfamiliar material.
        tile[:, : rng.integers(10, 15)] = rng.integers(0, 255, 3)
        yield tile, target


def fit(bank, seed, steps=500):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = SurfaceNet().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for j in range(steps):
        if j == int(steps * 0.8):
            opt.param_groups[0]["lr"] = 0.0006
        batch = [
            p for k in rng.integers(len(bank), size=10) for p in pair(bank[k], rng)
        ]
        x, y = map(np.stack, zip(*batch))
        pred = net(torch.from_numpy(x))
        loss = F.binary_cross_entropy_with_logits(
            pred, F.avg_pool2d(torch.from_numpy(y), 2), pos_weight=torch.tensor(3.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def spread(bank):
    offsets = []
    for _, core, tail in bank:
        for mat in frames(core):
            y, x = np.nonzero(cv.warpAffine(np.uint8(tail), mat, (48, 48)))
            offsets.extend(y[x >= 10] - 24)
    return max(1.0, float(np.std(offsets))) if offsets else None


class ZoneAttachment:
    @classmethod
    def learn(cls, images, validation, extent, seed):
        self = cls()
        self.side = extent.regions[0][2]
        self.minimum = 0.65 * extent.typical
        bank = examples(components(images[::3], extent.regions)[0])
        checks = examples(components(validation, extent.regions)[0])
        if len(bank) < 16 or len(checks) < 16:
            return None
        self.width = spread(bank)
        if self.width is None:
            return None
        self.net = fit(bank, seed)
        scores = [self.proposal(im, core)[0] for im, core, _ in checks]
        self.limit = float(np.percentile(scores, 5))
        return self if self.limit > 0 else None

    @torch.no_grad()
    def proposal(self, image, mask):
        best = 0.0, None
        for mat in frames(mask):
            tile = cv.warpAffine(image, mat, (48, 48))
            tile[:, :12] = 100
            score = cv.resize(
                self.net(torch.from_numpy(tile[None]))[0].numpy(), (48, 48)
            )
            count, labels = cv.connectedComponents(np.uint8(score > 0))
            for j in range(1, count):
                match = labels == j
                offset = np.nonzero(match)[0] - 24
                weight = np.exp(-0.5 * np.mean((offset / self.width) ** 2))
                strength = float(score[match].sum() * weight)
                if strength > best[0]:
                    best = strength, (mat, np.where(match, score, -10))
        return best

    def refine(self, image, mask):
        if mask.sum() < max(3, self.minimum):
            return mask
        scale = 112 / self.side
        if scale != 1:
            size = tuple(round(d * scale) for d in mask.shape[::-1])
            image = cv.resize(image, size)
            core = cv.resize(np.uint8(mask), size, interpolation=cv.INTER_NEAREST) > 0
        else:
            core = mask
        if core.sum() < 3:
            return mask
        strength, prediction = self.proposal(image, core)
        if prediction is None or strength < self.limit:
            return mask
        mat, score = prediction
        mat[:, :2] *= scale
        value = cv.warpAffine(
            score, cv.invertAffineTransform(mat), mask.shape[::-1], borderValue=-10
        )
        return mask | (value > 1.5)
