"""Predict normal end widths from the pose of a recurring component."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .axis_completion import Atlas, grid
from .slot_surface import SlotSurface


def profile(atlas, view):
    r = atlas.r
    span = max(1, round(atlas.size[0]))
    gray = view.max(2).astype("f")
    half = (span + 1) // 2
    mid = gray[r - half : r + half + 1, 2 * r - span : 2 * r + span + 1].mean()
    width = (gray[r - r // 2 : r + r // 2 + 1] > 0.55 * mid).sum(0)
    start = 2 * r + atlas.start // 3
    values = []
    for direction in (1, -1):
        w = width[::direction][start : start + atlas.start]
        values.extend(
            (
                w.max(),
                np.convolve(w, np.ones(min(len(w), span)), "valid").max(),
                w.sum(),
            )
        )
    return values


def observe(atlas, im):
    poses = atlas.candidates(im)
    rows = [
        [*p.axis, *p.center / im.shape[1::-1], *profile(atlas, p.crop(im, atlas.r))]
        for p in poses
    ]
    return poses, np.asarray(rows).reshape(-1, 10)


def fit(rows, seed):
    target = rows[:, 4:]
    mean = target.mean(0)
    scale = target.std(0).clip(1e-6)
    x = torch.FloatTensor(rows[:, :4])
    y = torch.FloatTensor((target - mean) / scale)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 6)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(1200):
            idx = torch.randint(len(x), (128,))
            loss = nn.functional.smooth_l1_loss(net(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(), mean, scale


def project(atlas, p, side, shape):
    """Project the flared end of the normal silhouette at the observed pose."""
    r = atlas.r
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    xy = grid([2 * r, r], p.axis * [1, -1], xx - p.center[0], yy - p.center[1])
    ref = atlas.foreground(atlas.reference)
    width = ref.sum(0)
    extent = width > width[2 * r]
    extent &= (np.arange(len(width)) - 2 * r) * (1 if side == 0 else -1) > 0
    local = np.uint8(ref & extent)
    local = cv.dilate(local, cv.getStructuringElement(cv.MORPH_CROSS, (3, 3)))
    return cv.remap(local, xy, None, cv.INTER_NEAREST) > 0


@dataclass
class EndProfile:
    atlas: Atlas
    net: nn.Module
    mean: np.ndarray
    scale: np.ndarray
    limits: dict

    @classmethod
    def learn(cls, train, val, seed):
        surface = SlotSurface.learn(train, val, seed)
        if surface is None:
            return None
        return cls.from_atlas(surface.model.atlas, train, val, seed)

    @classmethod
    def from_atlas(cls, atlas, train, val, seed):
        rows = np.vstack([observe(atlas, im)[1] for im in train])
        model = cls(atlas, *fit(rows, seed), {})
        calibration = np.vstack([rows, *[observe(atlas, im)[1] for im in val]])
        model.limits = {k: v.max(0) for k, v in model.errors(calibration).items()}
        return model

    @torch.no_grad()
    def errors(self, rows):
        actual = (rows[:, 4:] - self.mean) / self.scale
        expected = self.net(torch.FloatTensor(rows[:, :4])).numpy()
        # The third training target (total material) supplies context.
        # Only peak and sustained widths vote for a damaged end.
        return {
            k: v.reshape(-1, 2, 3)[:, :, :2].mean(2)
            for k, v in {"fixed": -actual, "neural": expected - actual}.items()
        }

    def options(self, im):
        poses, rows = observe(self.atlas, im)
        if len(poses) != self.atlas.count:
            return {}
        masks = {}
        for k, err in self.errors(rows).items():
            excess = err - self.limits[k]
            if excess.max() > 0:
                i, j = np.unravel_index(excess.argmax(), excess.shape)
                masks[k] = project(self.atlas, poses[i], j, im.shape[:2])
        return masks

    def predict(self, im, prior):
        return prior if prior.any() else self.options(im).get("neural", prior)
