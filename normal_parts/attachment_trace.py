"""Recover displaced and missing path sections at a predicted empty site."""

from dataclasses import dataclass

import numpy as np

from . import path_palette


def oriented(track, reverse, length):
    x, y, _ = track
    if reverse:
        return length - 1 - x[::-1], y[::-1]
    return x, y


def curves(samples, groups, tracks, length, pitch):
    for k, ((side, _, _), (patches, index, _)) in enumerate(
        zip(samples, groups, strict=True)
    ):
        _, _, center, edge = side
        target = center + (index - (len(patches) - 1) / 2) * pitch
        x, y = oriented(tracks[k // 2], k % 2, length)
        yield x - edge, y - target


def segments(observations, width):
    result = []
    for d, offset in observations:
        for end in range(3 * width, int(d[-1] / 2), width):
            if end <= d[0]:
                continue
            u = np.interp(np.linspace(d[0], end, 21), d, offset)
            result.append(u - u[0])
    return np.asarray(result)


def profile(sections):
    if not len(sections):
        return None
    last = sections[:, -1]
    energy = last @ last
    return (last @ sections) / energy if energy > 0 else None


@dataclass
class Trace:
    prior: np.ndarray
    band: np.ndarray
    shape: np.ndarray

    @classmethod
    def fit(cls, data, samples, groups, pitch, width):
        _, images, prior, labels = data
        length = images["train"][0].shape[1]
        observations = list(curves(samples, groups, labels["train"], length, pitch))
        shape = profile(segments(observations, width))
        if shape is None:
            return None
        deviations = [
            np.interp(np.arange(length // 2), d, offset) for d, offset in observations
        ]
        return cls(prior, np.percentile(np.abs(deviations), [90, 100], axis=0), shape)

    def extend(self, view, side, reverse, edge, target, width):
        track = path_palette.discover(path_palette.student.crop(view), self.prior)
        if track is None:
            return
        x, y = oriented(track, reverse, view.shape[1])
        d = x - edge
        if len(d) < 4 * width or not 0 < d[0] < d[-1] / 2:
            return
        pixels = view[:, ::-1] if reverse else view
        color = np.median(pixels[np.rint(y).astype(int).clip(0, len(view) - 1), x], 0)
        # Extrapolate toward the support to find the visible tip by color.
        sample = np.arange(-min(round(edge), 8 * width), int(d[-1] / 2))
        cols = round(edge) + sample
        mid = np.interp(sample, d, y)
        slope = np.polyfit(d[: 2 * width], y[: 2 * width], 1)[0]
        mid += slope * np.minimum(sample - d[0], 0)
        rows = np.arange(len(view))[:, None]
        distance = np.linalg.norm(pixels[:, cols].astype("f") - color, axis=2)
        best = np.where(abs(rows - mid) < width, distance, np.inf).min(0)
        gaps = np.flatnonzero((best >= np.median(distance) / 3) & (sample < d[0]))
        if not len(gaps):
            return
        start = gaps[-1] + 1
        self.paint(side, cols, sample, mid, start, round(d[0]), y[0], target, width)

    def paint(self, side, cols, sample, mid, start, first, height, target, width):
        if start >= len(sample) or first >= self.band.shape[1]:
            return
        # A displaced trace must rejoin the healthy range before the midpoint.
        end = start
        if abs(height - target) > self.band[1, first]:
            typical = self.band[0, sample.clip(0, self.band.shape[1] - 1)]
            stop = np.flatnonzero((sample >= first) & (abs(mid - target) <= typical))
            if not len(stop):
                return
            end = stop[0]
        if sample[end] <= 0:
            return
        expected = target + np.interp(
            sample, np.linspace(0, sample[end], len(self.shape)), self.shape
        ) * (mid[end] - target)
        rows = np.arange(len(side))[:, None]
        observed = (sample >= sample[start]) & (abs(rows - mid) <= width / 2)
        absent = (sample >= 0) & (abs(rows - expected) <= width / 2)
        side[:, cols] |= (sample < sample[end]) & (observed | absent)
