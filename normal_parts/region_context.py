"""Check spatial support for patch alarms and predict appearance between objects."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .interstitial import observations
from .region_damage import objects
from .region_novelty import RegionNovelty


def residual(net, z):
    mean, logs = net(z[..., :7]).chunk(2, -1)
    logs = logs.clamp_min(-5)
    return (z[..., 7:] - mean) * (-logs).exp(), logs


def fit(points, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(7, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 6)
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(3000):
        error, logs = residual(net, points[torch.randint(len(points), (1024,))])
        loss = (0.5 * error.square() + logs).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net.eval()


def observations_at(scan, im):
    row = np.column_stack(scan.detector.locate(im))
    return observations(im, *objects(scan.inventory, im, row)), row


@dataclass
class RelativeAppearance:
    net: nn.Module
    region: np.ndarray
    limits: np.ndarray

    @classmethod
    def learn(cls, scan, train, val, seed):
        rng = np.random.default_rng(seed)
        region = scan.inventory.region[::4, ::4]
        points = []
        for im in train:
            z, _ = observations_at(scan, im)
            near = z[(z[..., 4] > 0.85) & (z[..., 4] < 2.5) & region]
            if len(near):
                points.append(near[rng.integers(len(near), size=2000)])
        if not points:
            return None
        with torch.random.fork_rng(devices=[]):
            net = fit(torch.from_numpy(np.concatenate(points)), seed)
        obj = cls(net, region, np.ones(6))
        obj.limits = np.max(
            [obj.field(observations_at(scan, im)[0]).max((0, 1)) for im in val], 0
        )
        return obj

    @torch.no_grad()
    def field(self, z):
        mask = (z[..., 4] > 1.05) & (z[..., 4] < 2.3) & self.region
        e, _ = residual(self.net, torch.from_numpy(z))
        e = e.numpy().clip(-8, 8)
        e[~mask] = 0
        return np.dstack([abs(cv.blur(e, (w, w))) for w in [7, 15]])

    def extra(self, scan, image, before):
        # A local gap cannot explain a large absence or an unseen landmark.
        inv = scan.inventory
        if before.sum() >= np.median([m.sum() for m in inv.vacancy.masks]) * 2:
            return before
        z, row = observations_at(scan, image)
        if row[:-1, 2].min() <= 0:
            return before
        f = self.field(z) / self.limits.clip(1e-5)
        score = f[..., 3:].max(2)
        peaks = score > 2
        if not peaks.any():
            return before
        fine = f[..., :3].max(2)
        mask = (fine > 1) & (cv.dilate(np.uint8(peaks), np.ones((15, 15), "uint8")) > 0)
        return (
            before | mask.repeat(4, 0).repeat(4, 1)[: image.shape[0], : image.shape[1]]
        )


def agreement(novelty, image, outputs):
    """Only withdraw an existing mask when all scales support the same region."""
    old = outputs["prior"]
    new = outputs["resolved"]
    if not old.any() or np.array_equal(old, new):
        return new
    local = novelty.fields(image) / novelty.limits[novelty.labels].clip(1e-5)
    peak = np.unravel_index(local.max(2).argmax(), novelty.labels.shape)
    region = novelty.labels == novelty.labels[peak]
    return new if (local[region].max(0) > 1).all() else old


@dataclass
class RegionContext:
    prior: RegionNovelty
    relative: RelativeAppearance | None

    @property
    def scan(self):
        return self.prior.scan

    @classmethod
    def learn(cls, train, val, seed=42):
        prior = RegionNovelty.learn(train, val, seed)
        scan = prior.scan
        if scan.inventory is None:
            return cls(prior, None)
        return cls(prior, RelativeAppearance.learn(scan, train, val, seed))

    def masks(self, image):
        outputs = self.prior.masks(image)
        before = outputs["resolved"]
        if self.relative is None:
            return dict.fromkeys(("prior", "agreement", "empty", "joined"), before)
        checked = agreement(self.prior.novelty, image, outputs)
        joined = self.relative.extra(self.scan, image, checked)
        return {
            "prior": before,
            "agreement": checked,
            "empty": checked if checked.any() else joined,
            "joined": joined,
        }

    def predict(self, image):
        return self.masks(image)["joined"]
