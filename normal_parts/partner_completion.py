"""Reconstruct missing component geometry from the remaining observations."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .context import ContextNet
from .endpoint_surface import local_offset
from .linked import rectangle


@dataclass
class MaskedGeometry:
    net: ContextNet
    mean: np.ndarray
    scale: np.ndarray
    selected: np.ndarray
    error: np.ndarray
    baseline: np.ndarray

    @classmethod
    def learn(cls, train, validation, seed):
        train, validation = map(np.asarray, (train, validation))
        if (
            len(train) < 16
            or len(validation) < 8
            or train.ndim != 3
            or train.shape[1] < 2
            or train.shape[1:] != validation.shape[1:]
            or not np.isfinite(train).all()
            or not np.isfinite(validation).all()
        ):
            return None
        mean = train.mean(0)
        scale = train.std(0).clip(1e-6)
        with torch.random.fork_rng(devices=[]):
            net = ContextNet.fit((train - mean) / scale, seed)
        # Each destination is held out inside ContextNet. Only transfer features
        # that also beat an unconditional prediction on separate normal images.
        with torch.no_grad():
            x = torch.tensor((validation - mean) / scale, dtype=torch.float32)
            predicted = net(x).numpy() * scale + mean
        baseline = np.sqrt(np.mean((validation - mean) ** 2, 0))
        error = np.sqrt(np.mean((validation - predicted) ** 2, 0))
        selected = net.selected.numpy() & (error < baseline)
        if not selected.any():
            return None
        return cls(
            net, mean, scale, selected, np.where(selected, error, baseline), baseline
        )

    @torch.no_grad()
    def complete(self, observations, missing):
        codes = (np.asarray(observations) - self.mean) / self.scale
        codes[missing] = 0
        pred = self.net(torch.tensor(codes[None], dtype=torch.float32))[
            0, missing
        ].numpy()
        return (
            self.mean[missing]
            + np.where(self.selected[missing], pred, 0) * self.scale[missing]
        )


def tip(box, side, membership, width):
    """Trace the longest connected span out from the visible component."""
    x, _, w, _, _ = box
    start = round(x - w / 2 if side else x + w / 2)
    if start <= 0 or start >= membership.shape[1]:
        return None
    region = membership.copy()
    if side:
        region[:, start:] = False
    else:
        region[:, :start] = False
    _, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(region))
    if len(stats) < 2:
        return None
    label = 1 + stats[1:, 2].argmax()
    left, _, span, _, _ = stats[label]
    near = left + span if side else left
    if span < width or abs(near - start) > width:
        return None
    yy, xx = np.where(labels == label)
    end = xx.min() if side else xx.max()
    return end, np.median(yy[abs(xx - end) < width])


def recover(layout, surface, image, *, conditional=True):
    from .landmark_pair import bins

    if layout is None or layout.completion is None or surface is None:
        return None
    boxes = surface.boxes(image)
    if len(boxes) != 1:
        return None
    # The layout is fitted only when the landmark and silhouette frames agree.
    box = boxes[0]
    side = int(box[0] > layout.divider)
    membership = surface.palette[bins(image)] > 0
    offset = local_offset(box, side, membership, surface.width)
    anchor = tip(box, side, membership, surface.width)
    if offset is None or anchor is None:
        return None
    x, y = anchor
    if (x > layout.divider) == bool(side):
        return None
    model = layout.completion
    observed = model.mean.copy()
    observed[side] = [*box[2:4], offset]
    w, h, dy = (
        model.complete(observed, 1 - side) if conditional else model.mean[1 - side]
    )
    if min(w, h) <= 0:
        return None
    # With the cover gone the connection can reach the far edge of the
    # occupied window learned from changes in the normal aligned views.
    reach = 0.5 - layout.path.window[:, 0].min()
    center = x + (2 * side - 1) * reach * w
    mask = np.zeros(image.shape[:2], "uint8")
    rectangle(mask, [center, y - dy, w, h, 0], 1)
    return mask > 0 if mask.any() else None
