"""Self-supervised loss of color along a learned path between two components."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .loose_strand import LooseStrand
from .strand import Strand, corridor, trace
from .strip import StripNet


def field_fade(obs, values):
    color = np.median(obs, axis=(0, 1))
    d = color - color.mean()
    d = d / np.linalg.norm(d).clip(1)
    proj = obs @ d / (np.median(obs, axis=0) @ d).max().clip(1)
    r = max(1, obs.shape[1] // 4)
    valley = cv.blur(
        np.minimum(proj[:, : -2 * r], proj[:, 2 * r :]) - proj[:, r:-r], (1, 2 * r + 1)
    )
    out = np.zeros_like(values)
    margin = 2 * obs.shape[1]
    out[:, r:-r] = np.maximum(valley, 0) / (1 + np.exp(-values[:, r:-r]))
    out[:margin] = out[-margin:] = 0
    return out


def local_fade(obs, v, limit, cut=-1):
    valley = field_fade(obs, v)
    seeds = (valley > limit) & (v > cut)
    _, labels = cv.connectedComponents(np.uint8(v > cut))
    return np.isin(labels, np.unique(labels[seeds]))


class FadeNet(StripNet):
    @staticmethod
    def corrupt(z, y, x):
        def r():
            return torch.rand(len(z), 1, 1)

        t = y - r() * z.shape[1]
        u = x - r() * z.shape[2] + (r() - 0.5) * t * 0.25
        mask = (
            ((t / (r() * 17 + 3)) ** 2 + (u / (r() * 3.5 + 1)) ** 2) < 1
        ).float() * (r() > 0.2)
        mask = nn.functional.avg_pool2d(mask, 3, 1, 1, count_include_pad=False)
        gray = r() * 220 + torch.randn_like(mask) * r() * 45
        target = (gray[..., None] - (z[:, :, :, 3:6] + 1) * 128) / 32
        opacity = (mask * (0.3 + 0.7 * r()))[..., None]
        z[:, :, :, :3] = torch.lerp(z[:, :, :, :3], target, opacity)
        return mask

    def calibrate(self, samples):
        for obs in samples:
            v, _ = self.field(obs)
            self.peak = max(getattr(self, "peak", 0.0), float(field_fade(obs, v).max()))

    def localize(self, path, obs, score):
        values, _ = self.field(obs)
        keep = local_fade(obs, values, self.peak)
        along, across = np.where(keep)
        rows = np.rint(path[along]).astype(int) + across - obs.shape[1] // 2
        score[rows.clip(0, score.shape[0] - 1), along] = 0.95
        return bool(len(rows))


@dataclass
class PathReview:
    original: Strand
    detached: LooseStrand | None
    fade: Strand

    @classmethod
    def learn(cls, train, val, seed):
        original = Strand.learn(train, val, seed)
        if original is None:
            return None
        layout, turn, radius = original.layout, original.turn, original.radius

        def samples(images):
            return [
                s[2]
                for im in images
                if (s := trace(corridor(im, layout, turn), radius)) is not None
            ]

        with torch.random.fork_rng(devices=[]):
            net = FadeNet.learn(seed, samples(train))
        net.calibrate(samples(val))
        return cls(
            original,
            LooseStrand.learn(train, val, original),
            Strand(layout, turn, radius, net),
        )

    def supplement(self, im, previous):
        if previous.any():
            return previous
        if self.detached is not None:
            mask = self.detached.masks(im).get("matched")
            if mask is not None:
                return mask
        mask = self.fade.masks(im).get("local")
        if mask is not None:
            return mask
        return self.original.masks(im).get("local", previous)
