"""Refine coarse oriented matches by reconstructing normal appearances."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .texture import SAMPLES_PER_RADIUS, STRIP_SIZE


class PoseNet(nn.Module):
    """Spatial transformer trained without angle, location or defect annotations."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 12, 5, 2, 2),
            nn.SiLU(),
            nn.Conv2d(12, 16, 5, 2, 2),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, 2, 1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 8)),
            nn.Flatten(),
            nn.Linear(512, 48),
            nn.SiLU(),
            nn.Linear(48, 3),
        )
        self.half_width = None

    def forward(self, x):
        # Corrections are in sample units and radians, relative to the proposal.
        return self.net(F.avg_pool2d(x, 2)).tanh() * x.new_tensor([7, 7, 0.14])

    @staticmethod
    def views(image, lines, radius):
        axis = lines[:, 4:] - lines[:, 2:4]
        axis = axis / np.linalg.norm(axis, axis=1, keepdims=True).clip(1)
        normal = axis[:, ::-1] * [-1, 1]
        y, x = np.mgrid[-40:41, -16 : STRIP_SIZE + 16]
        start = lines[:, None, None, 2:4] + radius / 10
        points = start + radius / SAMPLES_PER_RADIUS * (
            axis[:, None, None] * x[..., None] + normal[:, None, None] * y[..., None]
        )
        return cv.remap(
            image, points.astype("f").reshape(-1, x.shape[1], 2), None, cv.INTER_LINEAR
        ).reshape(len(lines), *x.shape)

    @staticmethod
    def transform(images, pose):
        # Match the coordinate system of views, with the origin at the
        # first proposed endpoint so rotation errors grow with distance.
        h, w = images.shape[-2:]
        y, x = torch.meshgrid(
            torch.arange(h, device=images.device) - h // 2,
            torch.arange(w, device=images.device) - 16,
            indexing="ij",
        )
        dx, dy, a = pose[:, :, None, None].unbind(1)
        gx = (dx + a.cos() * x - a.sin() * y + 16) / (w - 1) * 2 - 1
        gy = (dy + a.sin() * x + a.cos() * y) / (h // 2)
        return F.grid_sample(images, torch.stack([gx, gy], -1), align_corners=True)

    @classmethod
    def fit(cls, images, rows, expected, lengths, radius, seed, steps=700):
        # Use only the same recurring inventories accepted by ExtentNet.
        samples = []
        labels = []
        for image, row in zip(images, rows):
            if row is None:
                continue
            lines = row[0]
            kinds = lines[:, 1].astype(int)
            if np.array_equal(np.bincount(kinds, minlength=len(expected)), expected):
                samples.append(cls.views(image, lines, radius))
                labels.extend(kinds)
        if not samples:
            return None
        torch.manual_seed(seed)
        x = (
            torch.tensor(np.concatenate(samples)[:, None], dtype=torch.float32) / 100
            - 1
        )
        y = torch.tensor(labels)
        reference = torch.stack(
            [x[y == k].median(0).values for k in range(len(expected))]
        )
        # Average reflected pairs to prevent a bias to either side of the axis.
        reference = (reference + reference.flip(2)) / 2
        model = cls()
        opt = torch.optim.AdamW(model.parameters(), lr=0.002)
        for i in range(steps):
            ids = torch.randint(len(x), (32,))
            inp = x[ids]
            if i % 2:
                inp = inp.flip(2)
            noise = torch.rand(len(ids), 3) * 2 - 1
            noisy = cls.transform(inp, noise * torch.tensor([3, 3, 0.06]))
            rec = cls.transform(noisy, model(noisy))
            error = F.smooth_l1_loss(rec, reference[y[ids]], beta=0.3, reduction="none")
            # Exclude padding introduced by the two resampling steps.
            loss = error[:, :, 14:-14, 9:-10].mean()
            if i == steps * 4 // 5:
                opt.param_groups[0]["lr"] = 0.0004
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            aligned = torch.cat(
                [cls.transform(batch, model(batch)) for batch in x.split(32)]
            )
        model.half_width = cls.texture_width(
            aligned[:, 0].numpy(), np.asarray(lengths)[labels]
        )
        return model

    @staticmethod
    def texture_width(aligned, lengths):
        """Measure how far the recurring axial texture extends on each side."""
        start = 16 + int(lengths.min() * 0.4)
        profiles = [
            np.abs(np.diff(crop[:, start : 16 + int(length)], axis=1)).mean(1)
            for crop, length in zip(aligned, lengths)
            if int(length) + 16 > start + 1
        ]
        if not profiles:
            return None
        median = np.median(profiles, axis=0)
        mid = len(median) // 2
        energy = (median[mid:] + median[mid::-1]) / 2
        boundary = np.flatnonzero(energy < np.median(energy))
        if not len(boundary) or boundary[0] == 0:
            return None
        return float(boundary[0] / SAMPLES_PER_RADIUS)

    @torch.no_grad()
    def refine(self, image, lines, radius):
        x = (
            torch.tensor(self.views(image, lines, radius)[:, None], dtype=torch.float32)
            / 100
            - 1
        )
        pose = (self(x).numpy() + self(x.flip(2)).numpy() * [1, -1, -1]) / 2
        axis = lines[:, 4:] - lines[:, 2:4]
        length = np.linalg.norm(axis, axis=1, keepdims=True)
        axis = axis / length.clip(1)
        normal = axis[:, ::-1] * [-1, 1]
        dx, dy, a = pose.T
        result = lines.copy()
        result[:, 2:4] += (
            radius / SAMPLES_PER_RADIUS * (axis * dx[:, None] + normal * dy[:, None])
        )
        result[:, 4:] = result[:, 2:4] + length * (
            axis * np.cos(a[:, None]) + normal * np.sin(a[:, None])
        )
        return result
