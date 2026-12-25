"""Discover repeatable colour regions and their spatial support from normal views."""

import itertools
from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.signal import find_peaks

from .palette import PaletteNet, choose, proposals
from .recurrence import RecurrenceNet
from .shared_size import SharedSize, sizes


def chroma(im):
    b, g, r = cv.split(im)
    return cv.max(cv.absdiff(b, g), cv.max(cv.absdiff(g, r), cv.absdiff(b, r)))


@dataclass
class Anchors:
    level: float
    hue: int
    spread: int
    membership: np.ndarray | None = None
    window: int = 1
    shared: SharedSize | None = None

    def mask(self, im):
        h = cv.cvtColor(im, cv.COLOR_BGR2HSV)[:, :, 0]
        distance = np.abs(h.astype(np.int16) - self.hue)
        mask = np.uint8(
            (chroma(im) > self.level)
            & (np.minimum(distance, 180 - distance) < self.spread)
        )
        size = 3
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((size, size), "uint8"))
        return mask

    @classmethod
    def learn(cls, normal, seed=42):
        if not np.ptp(normal[0]) and not np.ptp(normal):
            return None
        sample = normal[:: max(1, round(len(normal) / 45))]
        net = PaletteNet.learn(sample, seed)
        codes = net.encode(sample)
        found = choose(proposals(codes), RecurrenceNet.learn(seed))
        if found is None:
            return None
        label, window, centers, _ = found
        masks = codes == label
        areas = [a for m in masks if (a := sizes(m, window, centers)) is not None]
        shared = SharedSize.learn(areas, seed)
        # The network determines the count, positions and foreground examples.
        # Estimate a full-resolution color boundary from the chosen examples.
        x = np.stack([chroma(im[::3, ::3]) for im in sample])
        level = cv.threshold(x.reshape(-1, 1), 0, 255, cv.THRESH_OTSU)[0]
        hue = np.concatenate(
            [
                cv.cvtColor(im, cv.COLOR_BGR2HSV)[:, :, 0][m]
                for im, m in zip(sample, masks)
            ]
        )
        hist = np.bincount(hue, minlength=180)
        mode = hist.argmax()
        d = np.abs(np.arange(180) - mode)
        mass = np.bincount(np.minimum(d, 180 - d), weights=hist).cumsum() / hist.sum()
        spread = int(np.clip(np.searchsorted(mass, 0.85) * 2 + 1, 4, 14))
        membership = net.lookup() == codes[masks][0]
        return cls(level, int(mode), spread, membership, window, shared), centers


@dataclass
class Grid:
    axes: tuple[np.ndarray, np.ndarray]
    projection: np.ndarray | None = None

    def __getitem__(self, index):
        return self.axes[index]


def divider_plane(im, axes):
    projection = getattr(axes, "projection", None)
    if projection is None:
        return cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    return (
        cv.transform(im.astype("f"), projection[None])
        + 255 * np.maximum(-projection, 0).sum()
    )


def _ridges(signals, centers):
    axes = []
    for signal in signals:
        if len(signal) < 3 or not np.ptp(signal):
            return None
        peaks = find_peaks(
            signal,
            distance=max(1, len(signal) * 0.045),
            prominence=0.13 * np.ptp(signal),
        )[0]
        if len(peaks) < 2:
            return None
        axes.append(peaks)
    counts = np.histogram2d(*centers.T, bins=axes)[0]
    if counts.size != len(centers) or (counts != 1).any():
        return None
    return tuple(axes)


def partitions(normal, centers):
    """Learn a color contrast relative to occupied lines, then infer its sign."""
    if len(centers) < 2:
        return None
    sample = normal[::5]
    avg = np.mean(sample, axis=0)
    profiles = [avg.mean(i) for i in (0, 1)]
    # Rank-one reconstruction of line colors relative to typical interiors.
    residuals = []
    for profile, coord in zip(profiles, centers.T):
        indices = np.rint(coord).astype(int).clip(0, len(profile) - 1)
        residuals.append(profile - profile[indices].mean(0))
    direction = np.linalg.svd(np.concatenate(residuals), full_matrices=False)[2][0]
    direction /= np.abs(direction).sum()
    candidates = []
    for weight in (direction, -direction):
        axes = _ridges([p @ weight for p in profiles], centers)
        if axes is not None:
            candidates.append(Grid(axes, weight.astype("f")))
    if len(candidates) != 1:
        return None
    grid = candidates[0]
    # Keep the inexpensive byte-valued plane for local refinement only
    # when it reproduces the inferred boundaries exactly.
    gray = np.mean([cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in sample], 0)
    matches = _ridges([gray.mean(i) for i in (0, 1)], centers)
    if matches is not None and all(np.array_equal(a, b) for a, b in zip(matches, grid)):
        grid.projection = None
    return grid


def refine_axes(im, axes):
    gray = divider_plane(im, axes)
    result = []
    for i, peaks in enumerate(axes):
        signal = cv.GaussianBlur(gray.mean(i).astype("f")[:, None], (1, 7), 1.5).ravel()
        radius = round(np.diff(peaks).min() * 0.13)
        result.append(
            np.array(
                [
                    max(p - radius, 0)
                    + np.argmax(signal[max(0, p - radius) : p + radius + 1])
                    for p in peaks
                ]
            )
        )
        # A nearby bright object can shift a weak boundary. Check the
        # translation against the other ridges in the same photograph.
        delta = result[-1] - peaks
        typical = np.median(delta)
        result[-1] = np.where(
            abs(delta - typical) > radius * 0.65, peaks + round(typical), result[-1]
        )
    return Grid(tuple(result), axes.projection) if isinstance(axes, Grid) else result


def cells(axes):
    xs, ys = axes
    return [
        (int(x), int(y), int(xx - x), int(yy - y))
        for y, yy in itertools.pairwise(ys)
        for x, xx in itertools.pairwise(xs)
    ]


def mass_features(image, anchor, axes):
    """Measure colour support inside each inferred compartment."""
    mask = anchor.mask(image)
    features = []
    boxes = cells(refine_axes(image, axes))
    for x, y, w, h in boxes:
        region = mask[y : y + h, x : x + w]
        _n, _labels, stats, _ = cv.connectedComponentsWithStats(region)
        areas = stats[1:, 4]
        features.append(
            [region.sum(), np.max(areas, initial=0), np.sum(areas > 0.01 * w * h)]
        )
    return mask, boxes, np.float32(features)
