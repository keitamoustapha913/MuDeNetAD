"""Reconstruct a missing component from a transverse fragment and slot ownership."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .axis_completion import Pose, grid, poses
from .constellation import measurements
from .slot_surface import SlotSurface


def across(axis):
    return axis[::-1] * [-1, 1]


def patch(im, center, axis, r):
    y, x = np.mgrid[-16:17, -8:9]
    scale = r / 33
    return cv.remap(im, grid(center, axis, x * scale, y * scale), None, cv.INTER_LINEAR)


def examples(atlas, train, seed):
    rng = np.random.default_rng(seed)
    r = atlas.r
    for im in train[::2]:
        for p in atlas.candidates(im):
            view = p.crop(im, r)
            for cut in np.rint(np.linspace(atlas.start / 3, r / 3, 3)).astype(int):
                mask = atlas.foreground(view)
                mask[:, : 2 * r + cut] = False
                mask[:, 3 * r :] = False
                mask[: r // 2] = False
                mask[-r // 2 :] = False
                part = next(poses(mask, 1), None)
                if part is None or part.spread[1] > 0.6 * atlas.size[1]:
                    continue
                axis = across(part.axis)
                if axis[0] < 0:
                    axis = -axis
                if axis[0] < 0.95:
                    continue
                angle = rng.uniform(-0.28, 0.28)
                axis = np.cos(angle) * axis + np.sin(angle) * across(axis)
                offset = (part.center - [2 * r, r]) @ np.stack([axis, across(axis)], 1)
                yield (
                    patch(view, part.center, axis, r),
                    [*offset, axis[1] * atlas.size[1]],
                )


def train_pose(samples, seed):
    images, targets = zip(*samples, strict=True)
    x = torch.FloatTensor(np.stack(images)).permute(0, 3, 1, 2) / 255.0
    y = torch.FloatTensor(np.asarray(targets))
    mean = y.mean(0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(3, 8, 3),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 12, 3),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(12 * 6 * 2, 48),
            nn.SiLU(),
            nn.Linear(48, 3),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(500):
            idx = torch.randint(len(x), (64,))
            loss = nn.functional.smooth_l1_loss(net(x[idx]), y[idx] - mean)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(), mean


def limit_extension(mask, pose, slot, start):
    y, x = np.indices(mask.shape)
    along = (x - pose.center[0]) * pose.axis[0] + (y - pose.center[1]) * pose.axis[1]
    return mask & ((along <= start) | slot)


@dataclass
class FragmentModel:
    surface: SlotSurface
    net: nn.Module
    mean: torch.Tensor

    @classmethod
    def learn(cls, train, val, seed):
        surface = SlotSurface.learn(train, val, seed)
        if surface is None:
            return None
        samples = list(examples(surface.model.atlas, train, seed))
        if len(samples) < 64:
            return None
        return cls(surface, *train_pose(samples, seed))

    @torch.no_grad()
    def reconstruct(self, im, part, axis, neural):
        atlas = self.surface.model.atlas
        prediction = self.mean
        if neural:
            v = patch(im, part.center, axis, atlas.r)
            prediction = (
                prediction
                + self.net(torch.FloatTensor(v.transpose(2, 0, 1)[None]) / 255.0)[0]
            )
        dx, dy, sine = prediction.numpy()
        angle = -np.arcsin(np.clip(sine / atlas.size[1], -1, 1))
        normal = across(axis)
        return Pose(
            part.center - axis * dx - normal * dy,
            np.cos(angle) * axis + np.sin(angle) * normal,
            part.spread,
            part.area,
        )

    def options(self, im):
        s = self.surface
        atlas = s.model.atlas
        mass = measurements(im, s.cut, s.labels, atlas.count)[0][:, 0] / s.mass
        if mass.min() < 0.25 or mass.max() > 1.4:
            return {}
        parts = atlas.candidates(im)
        if not parts:
            return {}
        part = min(parts, key=lambda p: p.spread[1])
        if part.spread[1] >= s.model.short:
            return {}
        index = s.labels[tuple(np.rint(part.center).astype(int)[::-1])]
        if index < 0:
            return {}
        slot = s.labels == index
        pose = atlas.recover(im, part)
        previous = atlas.missing(im, pose)
        limited = limit_extension(previous, pose, slot, atlas.start)
        masks = {
            "before": previous,
            "limit": limited,
            "mean": limited,
            "neural": limited,
        }
        if part.spread[1] < 0.6 * atlas.size[1]:
            axis = across(part.axis)
            if axis @ pose.axis < 0:
                axis = -axis
            for key in ("mean", "neural"):
                choices = [
                    atlas.missing(im, self.reconstruct(im, part, u, key == "neural"))
                    for u in (axis, -axis)
                ]
                # Preserve the visible-line direction in a tie.
                masks[key] = min(choices, key=lambda m: int((m & ~slot).sum()))
        return masks

    def predict(self, im, prior):
        opts = self.options(im)
        if opts and np.array_equal(opts["before"], prior) and opts["neural"].any():
            return opts["neural"]
        return prior
