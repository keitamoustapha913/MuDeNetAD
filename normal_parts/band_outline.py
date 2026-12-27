"""Estimate visible material from variation across normal appearance groups."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .data import translate
from .material_profile import MaterialProfile
from .mode_tracks import detail, locate


def edges(view, pad):
    offsets = []
    for a in (view.swapaxes(0, 1), view):
        n = len(a) - 2 * pad
        mid = a.shape[1] // 2
        half = (a.shape[1] - 2 * pad) // 4
        strength = np.abs(np.diff(a[:, mid - half : mid + half], axis=0)).mean((1, 2))
        radius = min(pad - 1, n // 3)
        for center in (pad, pad + n):
            cols = np.arange(center - radius, center + radius + 1)
            offsets.append(int(cols[strength[cols - 1].argmax()] - center))
    return offsets


def patch_edges(tracks, aligned):
    result = []
    views = [detail(im) for im in aligned[::4]]
    for part in tracks.parts:
        w, h = part.dims
        pad = int(min(w, h) // 4)
        patches = []
        for im, view in zip(aligned[::4], views, strict=True):
            x, y, _ = locate(view, part.ref, part.box)
            x, y = int(x), int(y)
            patch = im[y - pad : y + h + pad, x - pad : x + w + pad]
            if patch.shape[:2] == (h + 2 * pad, w + 2 * pad):
                patches.append(patch)
        result.append(
            edges(np.median(patches, 0), pad) if patches and pad >= 2 else [0] * 4
        )
    return result


def outline(spread, fraction):
    mask = np.uint8(spread > fraction * spread.max())
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((13, 13), "B"))
    contours = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    filled = np.zeros_like(mask)
    if contours:
        cv.drawContours(filled, [max(contours, key=cv.contourArea)], 0, 1, -1)
    return filled > 0


@dataclass
class Outline:
    profile: MaterialProfile
    shapes: dict
    offsets: list

    @classmethod
    def fit(cls, profile, aligned):
        if profile is None:
            return None
        means = np.stack(
            [aligned[profile.labels == k].mean(0) for k in np.unique(profile.labels)]
        )
        spread = means.std(0).mean(2)
        shapes = {
            name: outline(spread, f)
            for name, f in (("low", 0.125), ("mid", 0.2), ("high", 0.25))
        }
        return cls(profile, shapes, patch_edges(profile.residual.tracks, aligned))

    def observe(self, im):
        m = self.profile
        shift, sim, valid, ok, score, _ = m.observe(im)
        if not ok.any():
            return [0.0, 0.0, 0.0, 0], {}
        z = translate(im, shift)
        b = m.residual.band
        x = b.orient(cv.blur(z, (7, 7))).astype("f")[ok]
        costs = (np.abs(x - m.mu[:, ok]) / (m.sd[:, ok] + 6)).mean((1, 2))
        stats = [
            float(sim),
            float(costs.min()),
            float(np.ptp(x, axis=1).mean()),
            int((score > 0.5).sum()),
        ]
        visible = np.ones(z.shape[:2], bool)
        view = detail(z)
        for part, (l, r, u, d) in zip(
            m.residual.tracks.parts, self.offsets, strict=True
        ):
            x, y, _ = locate(view, part.ref, part.box)
            x, y = int(x), int(y)
            w, h = part.dims
            visible[max(0, y + u) : y + h + d, max(0, x + l) : x + w + r] = False
        masks = {k: v & visible for k, v in self.shapes.items()}
        original = valid[::-1] if b.reverse else valid
        masks["coarse"] = self.shapes["mid"] & (original.T if b.axis else original)
        return stats, {
            k: translate(v.astype("B"), tuple(-a for a in shift)) > 0
            for k, v in masks.items()
        }

    def predict(self, im, prior, limits):
        stats, masks = self.observe(im)
        selected = choose(
            stats, limits, int(prior.sum()), int(self.profile.residual.band.cover.sum())
        )
        return (
            masks[selected] if selected is not None and masks[selected].any() else prior
        )


def limits_from(cal):
    if not cal:
        raise ValueError("Missing validation images")
    return (
        max(row[1] for row in cal),
        min(row[2] for row in cal),
        max(row[3] for row in cal),
    )


def choose(stats, limits, prior, area, mode="mid"):
    similarity, cost, chroma, count = stats
    ceiling, floor, normal = limits
    if (
        mode == "before"
        or prior <= area / 2
        or similarity < 0.95
        or count <= 2 * normal
    ):
        return None
    if mode == "all":
        return "mid"
    if cost <= ceiling or chroma < 0.75 * floor:
        return None
    return mode
