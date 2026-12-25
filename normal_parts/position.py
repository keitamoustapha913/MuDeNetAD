"""Discover spatial measurements that can be predicted from other instances."""

import cv2 as cv
import numpy as np
import torch

from .context import ContextNet
from .layout import chroma


def probes(image, boxes, width, threshold, index=None):
    """Sample candidate cross-sections in local frames oriented toward the group."""
    radius = round(width)
    window = max(1, round(width / 5))
    step = max(1, round(width / 20))
    starts = np.arange(0, 2 * radius - window + 2, step) - radius
    if index is not None:
        starts = starts[index : index + 1]
    across = np.arange(-radius, radius + 1)
    along = np.arange(starts[0], starts[-1] + window)
    center = boxes[:, :2].mean(0)
    positions = []
    for box in boxes:
        angle = np.deg2rad(box[4])
        u = np.array([np.cos(angle), np.sin(angle)])
        v = np.array([-u[1], u[0]])
        direction = 1 if (center - box[:2]) @ u >= 0 else -1
        xy = box[:2] + u * direction * along[None, :, None] + v * across[:, None, None]
        patch = cv.remap(image, xy.astype("f"), None, cv.INTER_LINEAR)
        active = chroma(patch) > threshold
        starts_local = starts - starts[0]
        cumulative = np.pad(active.cumsum(axis=1), ((0, 0), (1, 0)))
        mask = (
            cumulative[:, starts_local + window] - cumulative[:, starts_local]
            > window / 2
        )
        count = mask.sum(0)
        positions.append((across @ mask) / np.where(count, count, np.nan))
    return np.stack(positions)


class PositionNet:
    """Rank locations by masked reconstruction, then predict the chosen feature."""

    @classmethod
    def learn(cls, observations, seed):
        # Each object is hidden in turn. Its own measurements cannot inform
        # its prediction. Penalize locations that frequently lack evidence.
        x = np.asarray(observations)
        filled = np.nan_to_num(x)
        center = filled.mean((0, 1))
        scale = filled.std((0, 1)).clip(1)
        y = np.nan_to_num((x - center) / scale)
        search = ContextNet.fit(y, seed)
        with torch.no_grad():
            pred = search(torch.tensor(y, dtype=torch.float32)).numpy()
        error = np.mean((pred - y) ** 2, axis=(0, 1))
        gain = 1 - error / y.var(axis=(0, 1)).clip(0.01)
        strength = gain * np.isfinite(x).mean((0, 1))
        # A constant per-instance coordinate can be memorized from slot identity.
        strength[~search.selected.all(0).numpy()] = 0
        obj = cls()
        obj.index = int(strength.argmax())
        selected = x[:, :, obj.index]
        complete = selected[np.isfinite(selected).all(1)]
        obj.model = None
        obj.limit = 1.0
        if len(complete) >= 2 and strength[obj.index] > 0:
            obj.scale = max(float(np.nanstd(selected)), 1.0)
            obj.model = ContextNet.fit(complete[:, :, None] / obj.scale, seed)
        return obj

    def score(self, positions):
        if self.model is None or not np.isfinite(positions).all():
            return 0.0
        return float(self.model.deviations(positions[None, :, None] / self.scale).max())

    def calibrate(self, observations):
        for positions in observations:
            self.limit = max(self.limit, self.score(positions))


def relative_path(mask, boxes, samples=65):
    """Trace the center of the normal connecting material relative to its supports."""
    y, x = np.where(mask)
    if not len(x):
        return np.full(samples, np.nan)
    columns = np.arange(mask.shape[1])
    counts = np.bincount(x, minlength=len(columns))
    means = np.bincount(x, weights=y, minlength=len(columns)) / counts.clip(1)
    visible = counts > 0
    return np.interp(
        np.linspace(0, len(columns) - 1, samples), columns[visible], means[visible]
    ) - np.linspace(*boxes[:, 1], samples)


class PathNet(torch.nn.Module):
    """Predict lower and upper path quantiles from one endpoint at a time."""

    def __init__(self, samples):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(2, 32),
            torch.nn.SiLU(),
            torch.nn.Linear(32, 64),
            torch.nn.SiLU(),
            torch.nn.Linear(64, 2 * samples),
        )

    def forward(self, x):
        return self.net(x).reshape(len(x), 2, -1)

    @classmethod
    def learn(cls, boxes, offsets, masks, width, seed):
        paths = np.stack([relative_path(mask, b) for mask, b in zip(masks, boxes)])
        # The same normal path supervises both independent predictions.
        inputs = np.stack([boxes[:, :, 3], offsets], 2).reshape(-1, 2) / width
        target = np.repeat(paths, 2, axis=0) / width
        valid = np.isfinite(inputs).all(1) & np.isfinite(target).all(1)
        if not valid.any():
            return None
        x, y = [torch.tensor(t[valid], dtype=torch.float32) for t in (inputs, target)]
        torch.manual_seed(seed)
        model = cls(paths.shape[1])
        model.width = width
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
        quantiles = torch.tensor([0.01, 0.99])[None, :, None]
        for step in range(1200):
            if step == 1000:
                optimizer.param_groups[0]["lr"] = 0.0005
            ids = torch.randint(len(x), (128,))
            residual = y[ids, None, :] - model(x[ids])
            loss = torch.maximum(
                quantiles * residual, (quantiles - 1) * residual
            ).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return model.eval()

    @torch.no_grad()
    def localize(self, score, bounds, boxes, offsets, thickness):
        x = np.stack([boxes[:, 3], offsets], 1) / self.width
        paths = self(torch.tensor(x, dtype=torch.float32)).numpy() * self.width
        left, right = bounds
        columns = np.linspace(0, 1, right - left)
        reference = np.linspace(*boxes[:, 1], right - left)
        rows = np.arange(score.shape[0])[:, None]
        for lower, upper in paths:
            u = np.linspace(0, 1, len(lower))
            lo = reference + np.interp(columns, u, lower) - thickness / 2
            hi = reference + np.interp(columns, u, upper) + thickness / 2
            score[:, left:right][(rows >= lo) & (rows <= hi)] = 0.95
