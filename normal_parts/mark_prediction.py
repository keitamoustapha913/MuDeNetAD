"""Predict a hidden patch center and its uncertainty from healthy surfaces."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .mark_context import ContextVote, SurfaceContext, rings
from .mark_contrast import proposals
from .mark_frame import MarkFrame, rotate
from .material_marks import discover


def split(patches):
    """Keep disjoint cells so no visible input contains a hidden center pixel."""
    pixels = torch.from_numpy(np.stack(patches)).float().permute(0, 3, 1, 2) / 255
    if pixels.shape[1:] != (3, 33, 21):
        raise ValueError("Expected 33 by 21 color patches")
    cells = nn.functional.avg_pool2d(pixels, 3)
    core = torch.zeros(cells.shape[2:], dtype=torch.bool)
    core[4:7, 2:5] = True
    return cells[:, :, ~core].flatten(1), cells[:, :, core].flatten(1)


@dataclass
class Predictor:
    net: nn.Module
    input_mean: torch.Tensor
    input_scale: torch.Tensor
    target_mean: torch.Tensor
    target_scale: torch.Tensor

    @torch.no_grad()
    def score(self, patches):
        context, target = split(patches)
        x = (context - self.input_mean) / self.input_scale
        y = (target - self.target_mean) / self.target_scale
        mean, log_var = self.net(x).chunk(2, dim=1)
        error = (y - mean).square()
        scaled = error * (-log_var.clamp(-6, 4)).exp()
        return {
            "error": error.mean(1).numpy(),
            "scaled": scaled.mean(1).numpy(),
        }


@torch.random.fork_rng(devices=[])
def fit(patches, seed, *, steps=1200):
    if len(patches) < 2:
        return None
    torch.manual_seed(seed)
    x, y = split(patches)
    mx, sx = x.mean(0), x.std(0).clamp_min(0.01)
    my, sy = y.mean(0), y.std(0).clamp_min(0.01)
    x = (x - mx) / sx
    y = (y - my) / sy
    net = nn.Sequential(
        nn.Linear(x.size(1), 128),
        nn.SiLU(),
        nn.Linear(128, 96),
        nn.SiLU(),
        nn.Linear(96, 2 * y.size(1)),
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)
    for _ in range(steps):
        ids = torch.randint(len(x), (128,))
        mean, log_var = net(x[ids]).chunk(2, dim=1)
        log_var = log_var.clamp(-6, 4)
        loss = ((y[ids] - mean).square() * (-log_var).exp() + log_var).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return Predictor(net.eval(), mx, sx, my, sy)


def second(scores):
    """Require two distinct candidate centers to support a photo warning."""
    return float(np.partition(scores, -2)[-2]) if len(scores) >= 2 else 0.0


def footprint(shape, hits, *, mode="aligned"):
    """Extend solitary detections along the long axis of the sampled patch."""
    mask = np.zeros(shape, dtype="B")
    radii = [min(patch.shape[:2]) // 2 for _, patch in hits]
    for i, ((x, y, angle), patch) in enumerate(hits):
        r = radii[i]
        overlap = any(
            i != j and (x - a) ** 2 + (y - b) ** 2 <= (r + radii[j]) ** 2
            for j, ((a, b, _), _) in enumerate(hits)
        )
        if mode == "disk" or (mode != "all" and overlap):
            cv.circle(mask, (x, y), r, 1, -1)
        else:
            long = max(patch.shape[:2]) // 2
            degrees = np.degrees(angle) + (90 if mode == "cross" else 0)
            cv.ellipse(mask, (x, y), (long, r), float(degrees), 0, 360, 1, -1)
    return mask.astype(bool)


@dataclass
class RepeatedError:
    region: tuple
    predictor: Predictor
    limit: float
    support: float
    frame: MarkFrame | None = None
    footprint_mode: str = "aligned"
    context: SurfaceContext | ContextVote | None = None

    @classmethod
    def fit(cls, train, valid, seed, *, align=True, context=False, vote=True):
        if not len(train) or not len(valid):
            return None
        frame = MarkFrame.fit(train) if align else None
        if frame is not None:
            train = frame.training(train)
        region = discover(train)
        if region is None:
            return None
        patches, profiles = [], []
        for im in train:
            hits = proposals(im, region)
            patches.extend(p for _, p in hits)
            if context:
                profiles.append(rings(im, hits))
        model = fit(patches, seed)
        if model is None:
            return None
        detector = cls(region, model, 0, 0, frame)
        peaks, held = [], []
        for im in valid:
            aligned, _ = detector.align(im)
            hits, scores = detector.scan(aligned)
            peaks.append(second(scores))
            if context:
                held.append(rings(aligned, hits))
        if max(peaks) <= 0:
            return None
        detector.limit = max(peaks)
        detector.support = float(np.quantile(peaks, 0.9))
        if context:
            method = ContextVote if vote else SurfaceContext
            detector.context = method.fit(
                np.concatenate(profiles), np.concatenate(held), seed
            )
        return detector

    def align(self, image):
        return self.frame.align(image) if self.frame is not None else (image, 0)

    def scan(self, image):
        hits = proposals(image, self.region)
        if not hits:
            return [], np.empty(0)
        return hits, self.predictor.score([p for _, p in hits])["scaled"]

    def fill(self, image, prior):
        if prior.any():
            return prior
        image, turns = self.align(image)
        if image.shape[:2] != self.region[0].shape:
            raise ValueError("Surface image dimensions differ from training")
        hits, scores = self.scan(image)
        if second(scores) <= self.limit:
            if self.context is not None:
                return rotate(self.context.mask(image, hits, self.region[0]), -turns)
            return prior
        selected = [
            hit for hit, score in zip(hits, scores, strict=True) if score > self.support
        ]
        area = self.region[0]
        mask = footprint(area.shape, selected, mode=self.footprint_mode)
        return rotate(mask & area, -turns)

    def predict(self, image):
        return self.fill(image, np.zeros(image.shape[:2], dtype=bool))
