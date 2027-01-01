"""Learn asymmetric end profiles in the orientation of a healthy extension."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import shared_refit as previous
from .shared_ends import Ends, align


def sections(model, image):
    parts = model.parts
    reach = 2 * (np.where(parts.extension > 0)[1].min() - len(parts.body) // 2)
    if reach < 8:
        return
    half = round(1.8 * reach)
    height = round(1.1 * reach)
    margin = round(0.3 * reach)
    for quality, mats, crops in align(image, parts, model.poses):
        if quality < 0.85:
            continue
        mat = mats[model.side].copy()
        mat[:, :2] /= 2
        mat[:, 2] += mat[:, :2] @ [-reach - half, 2 * (len(crops[0]) // 2) - height]
        patch = cv.warpAffine(
            image,
            mat,
            (2 * half + 1, 2 * height + 1),
            flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
        )
        width = (
            (np.ptp(patch[margin:-margin], axis=2) > parts.threshold)
            .sum(0)
            .astype(float)
        )
        yield width, mat, patch


def windows(profile):
    mid = len(profile) // 2
    inner = round(mid / 4)
    outer = round(0.7 * mid)
    return (
        np.arange(mid - outer, mid - inner + 1),
        np.arange(mid + inner, mid + outer + 1),
    )


def excess(width, idx, base):
    return np.maximum(width[..., idx] - base, 0)


def offset(width, profile, idx, base):
    expected = excess(profile, idx, base)
    loss = expected.sum() - excess(width, idx, base).sum()
    center = np.average(idx, weights=expected)
    return round((center - len(profile) // 2) * loss / max(width.sum(), 1))


def occluded(patch, idx, light):
    h, w = patch.shape[:2]
    reach = round(w / 27)
    edge = idx[0] if idx[0] < w // 2 else idx[-1]
    region = patch[h // 4 : 3 * h // 4, edge - reach : edge + reach]
    return np.median(region) > light


@dataclass
class Chips:
    model: Ends
    profile: np.ndarray
    base: float
    limits: tuple

    @classmethod
    def learn(cls, model, images, valid):
        if model is None or not len(images) or not len(valid):
            return None
        train = [w for im in images for w, _, _ in sections(model, im)]
        calibration = [w for im in valid for w, _, _ in sections(model, im)]
        if not train or not calibration:
            return None
        profile = np.median(train, 0)
        mid = len(profile) // 2
        radius = round(mid / 8)
        base = np.median(profile[mid - radius : mid + radius + 1])
        bank = np.stack(train + calibration)
        limits = tuple(excess(bank, idx, base).sum(1).min() for idx in windows(profile))
        if min(limits) <= 0 or any(
            excess(profile, idx, base).sum() == 0 for idx in windows(profile)
        ):
            return None
        return cls(model, profile, base, limits)

    def options(self, image, prior):
        result = dict.fromkeys(("prior", "unguarded", "centered", "complete"), prior)
        parts = self.model.parts
        if prior.sum() >= 0.1 * parts.typical:
            return result
        for width, mat, patch in sections(self.model, image):
            for idx, limit in zip(windows(self.profile), self.limits, strict=True):
                if excess(width, idx, self.base).sum() >= limit:
                    continue
                shift = offset(width, self.profile, idx, self.base)
                y, x = np.indices(patch.shape[:2])
                for key, dx in (("centered", 0), ("complete", shift)):
                    aligned = np.interp(
                        x - dx,
                        np.arange(len(self.profile)),
                        self.profile,
                        left=0,
                        right=0,
                    )
                    end = (
                        (x >= idx[0])
                        & (x <= idx[-1])
                        & (aligned > self.base + 1)
                        & (abs(y - len(patch) // 2) < aligned / 2)
                    )
                    projected = (
                        cv.warpAffine(end.astype("f"), mat, prior.shape[::-1]) > 0.35
                    )
                    if not projected.any():
                        continue
                    if key == "complete":
                        result["unguarded"] = (
                            projected
                            if result["unguarded"] is prior
                            else result["unguarded"] | projected
                        )
                    if not occluded(patch, idx, parts.light):
                        result[key] = (
                            projected
                            if result[key] is prior
                            else result[key] | projected
                        )
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    chips: Chips | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        if base.refit is None:
            return cls(base, None)
        return cls(base, Chips.learn(base.base.ridge.model, images, valid))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.chips is None
            else self.chips.options(image, prior)["complete"]
        )
