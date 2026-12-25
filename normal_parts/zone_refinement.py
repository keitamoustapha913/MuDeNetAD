"""Refine a rough damage mask when normal material remains elsewhere in the zone."""

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .discontinuity import SurfaceNet
from .zone_surface import components, edit, views, windows


def sample(row, rng, mode):
    """Simulate incomplete and overextended alerts from normal components."""
    im, bg, mask, _ = row
    if mode < 3:
        out, target = edit(row, 5, rng)
        if mode == 1:
            out = im.copy()
        target = cv.dilate(target, np.ones((3, 3), "uint8"))
        seed = mask & (cv.absdiff(im, bg).max(2) > rng.uniform(60, 200))
    else:
        out, target = edit(row, 9 if mode < 5 else 7, rng)
        seed = target > 0
    size = int(rng.integers(1, 4))
    if rng.random() < 0.65:
        seed = cv.erode(np.uint8(seed), np.ones((size, size), "uint8"))
    else:
        seed = cv.dilate(np.uint8(seed), np.ones((size + 1, size + 1), "uint8"))
    return np.dstack([out, seed * 255]), target


def stain(row, rng, mode):
    """Attenuate channels over a soft patch of visible foreground."""
    im, bg, mask, _ = row
    core = mask & (cv.absdiff(im, bg).max(2) > rng.uniform(70, 160))
    y, x = np.nonzero(core)
    if not len(x):
        return im, np.zeros_like(core, "f")
    j = rng.integers(len(x))
    area = np.zeros_like(core, "uint8")
    cv.ellipse(
        area,
        (int(x[j]), int(y[j])),
        (int(rng.integers(3, 34)), int(rng.integers(2, 20))),
        rng.uniform(0, 180),
        0,
        360,
        1,
        -1,
    )
    target = area * core
    color = rng.uniform(0.1, 0.75, 3)
    color[rng.integers(3)] = rng.uniform(0.8, 1.05)
    alpha = cv.GaussianBlur(target.astype("f"), (7, 7), rng.uniform(0.5, 1.65))[
        :, :, None
    ]
    out = np.uint8(np.clip(im * (1 - alpha + alpha * color), 0, 255))
    return out, target.astype("f")


def train(body, seed, steps=600, *, generate=sample, channels=4, batch_size=9):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = SurfaceNet(channels).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for step in range(steps):
        if step == int(0.8 * steps):
            opt.param_groups[0]["lr"] = 0.0006
        batch = [
            generate(body[j], rng, i)
            for i, j in enumerate(rng.integers(len(body), size=batch_size))
        ]
        x, y = map(np.stack, zip(*batch))
        pred = net(torch.from_numpy(x))
        loss = F.binary_cross_entropy_with_logits(
            pred, F.avg_pool2d(torch.from_numpy(y), 2), pos_weight=torch.tensor(2.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


class ZoneMark:
    """Find color changes and trim an oversized local alert only with strong evidence."""

    @classmethod
    def learn(cls, body, regions, validation, seed):
        self = cls()
        self.regions = regions
        self.net = train(body, seed, 400, generate=stain, channels=3, batch_size=10)
        self.limit = max(0.0, max(float(self.scores(im).max()) for im in validation))
        return self

    @torch.no_grad()
    def scores(self, im):
        return self.net(torch.from_numpy(views(im, self.regions))).numpy()

    def predict(self, im):
        scores = self.scores(im)
        j = scores.max((1, 2)).argmax()
        if scores[j].max() <= self.limit:
            return None
        x, y, n = self.regions[j]
        mask = np.zeros(im.shape[:2], bool)
        mask[y : y + n, x : x + n] = cv.resize(scores[j], (n, n)) > -1
        return mask if mask.any() else None

    @torch.no_grad()
    def trim(self, tile, mask):
        score = self.net(torch.from_numpy(tile[None, :, :, :3]))[0].numpy()
        selected = cv.resize(score, mask.shape[::-1])
        # Require a fourfold margin in odds over the maximum normal response.
        if selected[mask].max() <= self.limit + np.log(4):
            return mask
        return mask & (selected > -1)


class ZoneRefinement:
    mark = None

    def ordinary(self, tile):
        return np.linalg.norm(tile.astype("f") - self.color, axis=2) < self.radius

    @classmethod
    def learn(cls, images, boxes, seed, validation=None):
        self = cls()
        self.regions = windows(boxes, images[0].shape[:2])
        body, _ = components(images[::3], self.regions)
        if len(body) < 16:
            return None
        pixels = np.concatenate([im[m] for im, bg, m, c in body[::3]]).astype("f")
        self.color = np.median(pixels, 0)
        self.radius = 2 * np.median(np.linalg.norm(pixels - self.color, axis=1))
        self.minimum = np.percentile([self.ordinary(im).sum() for im, *_ in body], 5)
        if self.minimum <= 0:
            return None
        self.net = train(body, seed)
        if validation is not None:
            self.mark = ZoneMark.learn(body, self.regions, validation, seed)
        return self

    @torch.no_grad()
    def refine(self, im, mask):
        if not mask.any():
            return mask

        def coverage(region):
            x, y, n = region
            return mask[y : y + n, x : x + n].sum()

        x, y, n = max(self.regions, key=coverage)
        area = np.s_[y : y + n, x : x + n]
        tile = cv.resize(np.dstack([im[area], np.uint8(mask[area]) * 255]), (112, 112))
        # Separate local changes from changes next to intact material.
        remaining = self.ordinary(tile[:, :, :3]) & (tile[:, :, 3] < 128)
        if remaining.sum() < self.minimum:
            if self.mark is None or not mask[area].any():
                return mask
            result = mask.copy()
            result[area] = self.mark.trim(tile, mask[area])
            return result
        score = self.net(torch.from_numpy(tile[None]))[0].numpy()
        updated = cv.resize(score, (n, n)) > 0
        if not (updated & mask[area]).any():
            return mask
        result = mask.copy()
        result[area] = updated
        return result
