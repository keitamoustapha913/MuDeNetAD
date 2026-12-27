"""Learn partial occlusions around a discovered material boundary."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .data import pose, translate
from .discontinuity import SurfaceNet


def occlude(crop, rng):
    n = len(crop)
    alpha = np.zeros((n, n), "f")
    center = tuple(rng.integers(0, n, size=2).tolist())
    width = int(rng.integers(n // 16, n // 2))
    height = int(rng.integers(width, n + 1))
    angle = rng.normal(0, 24)
    poly = cv.boxPoints((center, (width, height), angle))
    cv.fillConvexPoly(alpha, np.int32(poly), 1)
    alpha = cv.GaussianBlur(alpha, (9, 9), rng.uniform(0.5, 2))
    y, x = np.indices((n, n))
    wave = np.sin(
        (x * np.cos(np.deg2rad(angle)) + y * np.sin(np.deg2rad(angle)))
        * rng.uniform(0.05, 0.4)
    )
    shade = rng.uniform(-50, 50) * wave[..., None]
    mode = rng.integers(4)
    if mode == 0:
        color = np.flip(crop, axis=0).astype("f")
    elif mode == 1:
        color = rng.uniform(40, 255, size=3)
    elif mode == 2:
        color = rng.uniform(50, 255) + rng.normal(0, 15, size=3)
    else:
        color = crop.astype("f") + rng.uniform(40, 160)
    result = crop + ((color + shade).clip(0, 255) - crop) * alpha[
        ..., None
    ] * rng.uniform(0.4, 1)
    return np.uint8(result.clip(0, 255)), alpha


@dataclass
class Intrusion:
    template: np.ndarray
    band: object
    box: tuple
    means: np.ndarray
    net: SurfaceNet

    @classmethod
    def fit(cls, profile, aligned, seed):
        if profile is None or profile.residual.band is None:
            return None
        residual = profile.residual
        b = residual.band
        template = residual.tracks.template
        y, x = np.nonzero(b.orient(template > 0.5))
        if not len(y) or b.start <= y.min():
            return None
        span = b.start - y.min()
        pad = max(1, int(span // 6))
        box = (
            max(0, int(y.min() - pad)),
            min(len(b.cover), int(b.start + span)),
            max(0, int(x.min() - pad)),
            min(b.cover.shape[1], int(x.max() + pad)),
        )
        if min(box[1] - box[0], box[3] - box[2]) < 64:
            return None
        model = cls(template, b, box, None, None)
        crops = np.stack([model.crop(im) for im in aligned])
        labels = profile.labels
        model.means = np.stack(
            [crops[labels == k].mean(0).astype("B") for k in range(labels.max() + 1)]
        )
        inputs = np.concatenate([crops, model.means[labels]], axis=3)
        with torch.random.fork_rng(devices=[]):
            model.net = SurfaceNet.learn(
                inputs, seed, steps=800, damage=occlude, clean_every=4
            )
        return model

    def crop(self, z):
        top, bottom, left, right = self.box
        return self.band.orient(z)[top:bottom, left:right]

    def observe(self, im):
        shift = pose(im, self.template)
        v = self.crop(translate(im, shift))
        start = self.band.start - self.box[0]
        index = (
            np.abs(self.means[:, start:].astype("f") - v[start:])
            .mean((1, 2, 3))
            .argmin()
        )
        raw = self.net.raw(np.dstack([v, self.means[index]]))
        return shift, cv.resize(raw, v.shape[1::-1])

    def restore(self, mask, shift):
        y0, y1, x0, x1 = self.box
        full = np.zeros_like(self.band.cover, dtype="B")
        full[y0:y1, x0:x1] = mask
        if self.band.reverse:
            full = full[::-1]
        if self.band.axis:
            full = full.T
        return translate(full, tuple(-v for v in shift)) > 0

    def options(self, im):
        shift, raw = self.observe(im)
        start = self.band.start - self.box[0]
        margin = max(1, start // 12)
        stats = {}
        masks = {}
        for name, threshold in (
            ("soft", -3),
            ("mid", -1),
            ("base", 0),
            ("firm", 2),
            ("hard", 4),
        ):
            mask = raw > threshold
            stats[name] = [int(mask[: start - margin].sum()), int(mask.sum())]
            if mask.any():
                masks[name] = self.restore(mask, shift)
        for name, threshold in (("grow", 0), ("wide", -1), ("tight", 1)):
            _, labels = cv.connectedComponents(np.uint8(raw > threshold))
            ids = np.unique(labels[raw > 2])
            mask = np.isin(labels, ids[ids > 0])
            stats[name] = [int(mask[: start - margin].sum()), int(mask.sum())]
            if mask.any():
                masks[name] = self.restore(mask, shift)
        return stats, masks

    def predict(self, im, prior, limits):
        stats, masks = self.options(im)
        key = choose(stats, limits, int(prior.sum()), int(self.band.cover.sum()))
        return masks.get(key, prior)


def limits_from(cal):
    if not cal:
        raise ValueError("Missing validation images")
    return {k: max(row[k][1] for row in cal) for k in ("firm", "hard")}


def choose(stats, limits, prior, area, mode="grow"):
    above, total = stats["firm"]
    if (
        mode == "before"
        or total <= 2 * limits["firm"]
        or stats["hard"][1] <= limits["hard"]
    ):
        return None
    if mode == "unrestricted":
        return "grow"
    if prior > area / 3 or (above < 0.05 * total and prior > 0.5 * total):
        return None
    if mode == "stable":
        if 0.8 * stats["grow"][1] < prior < 1.2 * stats["grow"][1]:
            return None
        return "grow"
    return mode
