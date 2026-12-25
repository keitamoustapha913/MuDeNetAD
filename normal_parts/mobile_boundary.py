"""Learn rough patches beside an existing gap from normal views and synthetic edits."""

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .discontinuity import SurfaceNet


def patch(image, rng, mode):
    """Leave a quarter of the crops intact and preserve normal context around edits."""
    y, x = [rng.integers(d - 64) for d in image.shape]
    tile = image[y : y + 64, x : x + 64].astype("f")
    target = np.zeros((64, 64), "f")
    if mode >= 4:
        center = rng.integers(8, 56, 2)
        points = rng.integers(-28, 29, (rng.integers(3, 8), 2))
        cv.fillConvexPoly(target, cv.convexHull(np.int32(points + center)), 1)
        noise = rng.normal(size=tile.shape).astype("f")
        noise = cv.GaussianBlur(noise, (7, 7), rng.uniform(0.35, 1.35))
        noise *= rng.uniform(10, 38) / noise.std()
        tile += cv.GaussianBlur(target, (5, 5), 0.75) * noise
    return np.uint8(np.clip(tile, 0, 255)), target


def inputs(images):
    rows = []
    for image in images:
        z = image.astype("f")
        coarse = z - cv.GaussianBlur(z, (9, 9), 2)
        fine = z - cv.GaussianBlur(z, (5, 5), 0.8)
        rows.append(np.stack([z, 128 + 4 * coarse, 128 + 8 * fine], 2).clip(0, 255))
    return torch.from_numpy(np.stack(rows))


def fit(images, seed, steps=650):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = SurfaceNet().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for j in range(steps):
        if j == int(0.8 * steps):
            opt.param_groups[0]["lr"] = 0.0006
        batch = [
            patch(images[k], rng, i)
            for i, k in enumerate(rng.integers(len(images), size=16))
        ]
        x, y = map(np.stack, zip(*batch))
        pred = net(inputs(x))
        loss = F.binary_cross_entropy_with_logits(
            pred, F.avg_pool2d(torch.from_numpy(y), 2), pos_weight=torch.tensor(2.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def merge(mask, score):
    """Replace a one-pixel margin of the initial dilation with connected evidence."""
    count, labels = cv.connectedComponents(np.uint8(score > 0.5))
    active = np.bincount(labels[mask], minlength=count) > 10
    active[0] = False
    core = cv.erode(np.uint8(mask), np.ones((3, 3), "uint8")) > 0
    return core | active[labels] if core.any() else mask


class MobileBoundary:
    @classmethod
    def learn(cls, train, seed):
        if not len(train) or min(train[0].shape[:2]) <= 64:
            return None
        self = cls()
        self.net = fit([cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in train], seed)
        return self

    @torch.no_grad()
    def response(self, gray):
        scores = []
        for axes in [(), (0,), (1,), (0, 1)]:
            v = self.net(inputs([np.flip(gray, axes)]))[0].numpy()
            scores.append(np.flip(cv.resize(v, gray.shape[::-1]), axes))
        return np.mean(scores, 0)

    def refine(self, image, mask):
        return merge(mask, self.response(cv.cvtColor(image, cv.COLOR_BGR2GRAY)))
