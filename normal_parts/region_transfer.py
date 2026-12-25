"""Look for small patches of other materials inside a learned inventory region."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .patch_origin import inputs


@dataclass
class RegionTransfer:
    net: nn.Module
    region: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    typical: np.ndarray
    spread: np.ndarray
    limits: np.ndarray | None = None

    @classmethod
    def learn(cls, origin, inventory, train, val, seed):
        if inventory is None:
            return None
        region = (
            cv.resize(
                inventory.region.astype("uint8"),
                origin.labels.shape[::-1],
                interpolation=cv.INTER_NEAREST,
            )
            > 0
        )
        distance = cv.distanceTransform(np.uint8(~region), cv.DIST_L2, 5)
        donor = distance > distance.max() * 0.1
        if not donor.any() or not region.any():
            return None
        base = np.stack([inputs(im)[:, :, :6] for im in train[::4]])
        mean, scale = origin.center[:6], origin.scale[:6]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Linear(6, 32),
                nn.SiLU(),
                nn.Linear(32, 16),
                nn.SiLU(),
                nn.Linear(16, 1),
            )
            opt = torch.optim.AdamW(net.parameters(), lr=0.009)
            xs = [
                torch.tensor((base[:, m].reshape(-1, 6) - mean) / scale)
                for m in [region, donor]
            ]
            target = torch.arange(2).float().view(2, 1).expand(2, 512)
            for _ in range(600):
                z = torch.stack([x[torch.randint(len(x), (512,))] for x in xs])
                loss = nn.functional.binary_cross_entropy_with_logits(
                    net(z).squeeze(2), target
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        texture = base[..., 3]
        model = cls(
            net.eval(), region, mean, scale, texture.mean(0), texture.std(0) + 0.1
        )
        model.limits = np.max([model.fields(im).max((0, 1)) for im in val], 0)
        return model

    @torch.no_grad()
    def fields(self, image):
        v = inputs(image)[:, :, :6]
        t = torch.tensor((v - self.mean) / self.scale)
        outside = self.net(t).sigmoid().numpy()[:, :, 0]
        contrast = ((v[..., 3] - self.typical) / self.spread).clip(0)

        def smooth(x, n):
            return cv.blur(x * self.region, (n, n)) * self.region

        return np.dstack(
            [
                smooth(outside, 11),
                smooth(contrast, 7),
                smooth(outside * contrast, 7),
                smooth(outside, 7),
            ]
        )

    def masks(self, image, prior, row, inventory):
        fields = self.fields(image)
        candidate = cv.resize(fields[..., 3], image.shape[1::-1]) > 0.5
        # A local insertion should leave the inventory visible and occupy less
        # than a typical share of the region. Keep previous vacancy decisions.
        visible = (row[:-1, 2] >= inventory.vacancy.threshold).all()
        local = (
            visible
            and 0
            < candidate.sum() * len(inventory.vacancy.masks)
            < inventory.region.sum()
        )
        votes = fields[..., :3].max((0, 1)) > self.limits[:3]
        decisions = {
            key: candidate if local and votes[i] else prior
            for i, key in enumerate(("outside", "contrast", "transfer"))
        }
        # A local hypothesis cannot explain a complete inventory exchange.
        complete = prior[inventory.region].all()
        decisions["consensus"] = (
            candidate if local and votes.sum() >= 2 and not complete else prior
        )
        return decisions
