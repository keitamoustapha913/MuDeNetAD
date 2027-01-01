"""Align discovered components at working resolution before checking print detail."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import shared_discoloration as previous
from .shared_variants import Variants, register


def crop(im, shift, box):
    a, b, w, h = box * 4
    x = a - shift[1] * 4 - 32
    y = b - shift[0] * 4 - 32
    matrix = np.float32([[1, 0, x], [0, 1, y]])
    patch = cv.warpAffine(
        im,
        matrix,
        (int(w + 64), int(h + 64)),
        flags=cv.INTER_NEAREST | cv.WARP_INVERSE_MAP,
        borderMode=cv.BORDER_REFLECT,
    )
    return patch, np.array([x, y])


def align(im, t, refine=True):
    h, w = t.shape[:2]
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    r = cv.cvtColor(t, cv.COLOR_BGR2GRAY).astype("f")
    corr = cv.matchTemplate(g, r[5:-5, 5:-5], cv.TM_CCOEFF_NORMED)
    _, v, _, (x, y) = cv.minMaxLoc(corr)
    mat = np.float32([[1, 0, x - 5], [0, 1, y - 5]])
    if refine:
        try:
            _, fit = cv.findTransformECC(
                r, g, mat.copy(), cv.MOTION_EUCLIDEAN, (3, 20, 1e-4), None, 3
            )
            if abs(fit[0, 1]) < 0.2 and abs(fit[:, 2] - mat[:, 2]).max() < 12:
                mat = fit
        except cv.error:
            # Constant or unrelated patches can fail to converge.
            pass
    patch = cv.warpAffine(im, mat, (w, h), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)
    return patch, mat, v


def prototype(crops):
    centers = [im[32:-32, 32:-32] for im in crops]
    median = np.median(centers, axis=0).astype("B")
    t = min(centers, key=lambda v: np.mean((v.astype("f") - median) ** 2))
    for _ in range(3):
        t = np.median([align(im, t)[0] for im in crops], axis=0).astype("B")
    return t


def features(im):
    x = im.astype("f")
    g = cv.cvtColor(x, cv.COLOR_BGR2GRAY)
    return np.dstack(
        [
            cv.blur(x, (3, 3)),
            cv.blur(x, (7, 7)),
            cv.blur(abs(g - cv.blur(g, (7, 7))), (5, 5)),
        ]
    )


def residual(patch, stats):
    mean, sd = stats
    z = (features(patch) - mean) / (sd + np.array([8] * 6 + [4]))
    return np.sqrt(np.mean(z**2, axis=2))


def seeds(score):
    return cv.blur(score, (5, 5))[6:-6, 6:-6]


def outline(score, limit):
    _, labels, stats, _ = cv.connectedComponentsWithStats(
        (score > max(1.6, 0.6 * limit)).astype("B")
    )
    peaks = np.unique(labels[6:-6, 6:-6][seeds(score) > limit])
    mask = np.isin(labels, peaks) & (labels > 0) & (stats[:, 4] > 18)[labels]
    if mask.mean() > 0.30:
        mask[:] = False
    return mask


@dataclass
class Print:
    box: np.ndarray
    templates: list
    stats: list
    limits: list
    confidence: float

    @classmethod
    def learn(cls, box, crops, groups, n):
        templates = [
            prototype([im for im, g in zip(crops[:n], groups[:n]) if g == k])
            for k in np.unique(groups[:n])
        ]
        stats = []
        limits = []
        for refine in [False, True]:
            pairs = [align(im, templates[g], refine) for im, g in zip(crops, groups)]
            bank = np.stack([features(p[0]) for p in pairs[:n]])
            refs = []
            for k in range(len(templates)):
                local = bank[groups[:n] == k]
                refs.append((local.mean(0), local.std(0)))
            stats.append(refs)
            limits.append(
                1.25
                * max(
                    seeds(residual(p[0], refs[g])).max() for p, g in zip(pairs, groups)
                )
            )
        return cls(box, templates, stats, limits, 0.75 * min(p[2] for p in pairs))

    def predict(self, image, shift, label, refine):
        im, origin = crop(image, shift, self.box)
        g = label if len(self.templates) > 1 else 0
        patch, matrix, v = align(im, self.templates[g], refine)
        if v < self.confidence:
            return None
        score = residual(patch, self.stats[refine][g])
        region = outline(score, self.limits[refine])
        matrix[:, 2] += origin
        return (
            cv.warpAffine(
                region.astype("B"), matrix, image.shape[1::-1], flags=cv.INTER_NEAREST
            )
            > 0
        )


@dataclass
class Imprint:
    model: Variants
    refs: list

    @classmethod
    def learn(cls, parts, images, valid):
        if parts is None:
            return None
        model = parts.model
        samples = [*images, *valid]
        registered = [register(im) for im in samples]
        groups = np.array([model.scores(x)[2] for x, _ in registered])
        groups[: len(images)] = model.labels
        row, col = model.crop
        cx, cy = (col.start + col.stop) / 2, (row.start + row.stop) / 2
        refs = []
        for box in parts.boxes.copy():
            a, b, w, h = box
            if min(w, h) < 4:
                continue
            nested = a <= cx < a + w and b <= cy < b + h
            # Include a margin along the narrow dimension.
            short = int(np.argmin(box[2:]))
            if max(w, h) > 2 * min(w, h):
                box[short] -= 2
                box[short + 2] += 4
            crops = [crop(im, s, box)[0] for im, (_, s) in zip(samples, registered)]
            refs.append(
                Print.learn(
                    box, crops, groups if nested else np.zeros_like(groups), len(images)
                )
            )
        return cls(model, refs) if refs else None

    def options(self, image, prior):
        result = {
            "prior": prior,
            "translation": prior.copy(),
            "rigid": prior.copy(),
            "complete": prior,
        }
        if prior.sum() > 0.5 * max(np.prod(p.box[2:] * 4) for p in self.refs):
            return result
        x, shift = register(image)
        label = self.model.scores(x)[2]
        for ref in self.refs:
            for key, refine in [("translation", False), ("rigid", True)]:
                mask = ref.predict(image, shift, label, refine)
                if mask is not None:
                    result[key] |= mask
        # Both alignment methods must find new evidence in a common location.
        if (result["translation"] & result["rigid"] & ~prior).any():
            result["complete"] = result["rigid"]
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    imprint: Imprint | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        return cls(base, Imprint.learn(base.base.base.placements, images, valid))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.imprint is None
            else self.imprint.options(image, prior)["complete"]
        )
