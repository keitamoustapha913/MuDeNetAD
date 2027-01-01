"""Inspect extra shapes and unfamiliar texture around learned openings."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import shared_endcap as previous
from . import shared_residue as dense
from . import shared_shade as color
from .shared_arcs import locate


def annulus(shape, center, inner, outer):
    mask = np.zeros(shape, "B")
    point = tuple(np.rint(center).astype(int))
    cv.circle(mask, point, round(outer), 1, -1)
    cv.circle(mask, point, round(inner), 0, -1)
    return mask > 0


def small_hole(image, depth, inner, outer):
    gray = cv.GaussianBlur(cv.cvtColor(image, cv.COLOR_BGR2GRAY), (3, 3), 0.8)
    theta = np.arange(48) * np.pi / 24
    directions = np.c_[np.cos(theta), np.sin(theta)]
    grid = np.arange(0.2, 2.7, 0.1)[:, None, None] * directions
    best = (0.0, None, 0.0)
    for level in range(40, 161, 10):
        for c in cv.findContours(
            (gray < level).astype("B"), cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE
        )[0]:
            area = -cv.contourArea(c, oriented=True)
            if not np.pi * (inner * 0.37) ** 2 < area <= np.pi * (inner * 0.62) ** 2:
                continue
            (x, y), radius = cv.minEnclosingCircle(c)
            if depth[round(y), round(x)] < outer or area < 0.75 * np.pi * radius**2:
                continue
            r = np.sqrt(area / np.pi)
            xy = [x, y] + grid * r
            b = cv.remap(gray, xy.astype("f"), None, cv.INTER_LINEAR).astype("f")
            contrast = np.percentile(b[10:18].mean(0), 15) - b[:5].mean()
            if contrast > best[0]:
                best = (contrast, (x, y), r)
    return best


def angular(fields, inner, outer):
    """Compare angular repetition separately at each frequency."""
    ring = fields[:, inner : outer + 1].astype("f")
    return np.abs(np.fft.rfft(ring, axis=-1)).mean(1)[:, 6:26]


def slender(image, shade, residue):
    """Downweight thin glints that the network assigns to ordinary shafts."""
    items = []
    for n, _, xy in color.groups(image, shade.ref):
        if n < 50:
            continue
        x, y = xy.T
        if np.median(shade.depth[y, x]) <= shade.width:
            continue
        items.append(xy)
    if not items:
        return 0.0, None
    background = dense.predict_maps(residue.net, [dense.channels(image)])[0, 0]
    best = (0.0, None)
    for xy in items:
        x, y = xy.T
        width, length = np.sqrt(np.maximum(0, np.linalg.eigvalsh(np.cov(xy.T))))
        score = (
            background[y // 4, x // 4].mean() * length * np.sqrt(len(x)) / (1 + width)
        )
        if score > best[0]:
            best = (score, xy)
    return best


@dataclass
class Unusual:
    shade: color.Shade
    residue: dense.Residue
    inner: int
    outer: int
    contrast: float
    frequencies: np.ndarray
    limit: float
    samples: int

    @classmethod
    def learn(cls, shade, residue, images, valid):
        if shade is None or residue is None or not len(images) or not len(valid):
            return None
        model = residue.model.model
        # The smallest healthy opening supplies the reference scale.
        radii = []
        for _, mask in model.references:
            y, x = np.where(mask)
            if len(y):
                radii.append(
                    np.hypot(y - (mask.shape[0] - 1) / 2, x - (mask.shape[1] - 1) / 2)
                )
        if not radii:
            return None
        inner, outer = (
            np.rint(np.percentile(min(radii, key=np.mean), [2, 98]))
            .astype(int)
            .tolist()
        )
        if not 4 <= inner < outer < shade.width:
            return None
        powers = []
        contrasts = []
        limit = 0.0
        peak = 0.0
        for im in [*images, *valid]:
            data = locate(im, model, shade.width)
            if data is None:
                return None
            _, fields = data
            powers.append(angular(fields, inner, outer))
            contrasts.extend(
                fields[:, inner : outer + 1].mean((1, 2))
                - fields[:, : inner // 2].mean((1, 2))
            )
            peak = max(peak, small_hole(im, shade.depth, inner, outer)[0])
            limit = max(limit, slender(im, shade, residue)[0])
        typical = np.median(contrasts)
        if typical <= 0 or limit <= 0:
            return None
        return cls(
            shade,
            residue,
            inner,
            outer,
            max(1.5 * peak, typical / 2),
            np.maximum(1, np.max(powers, (0, 1))) * 1.5,
            limit * 1.5,
            len(contrasts),
        )

    def options(self, image, prior):
        result = dict.fromkeys(
            ("prior", "small", "periodic", "thin", "complete"), prior
        )
        if prior.any():
            return result
        score, pt, r = small_hole(image, self.shade.depth, self.inner, self.outer)
        if score > self.contrast:
            result["small"] = annulus(prior.shape, pt, r, 2.1 * r)
        data = locate(image, self.residue.model.model, self.shade.width)
        if data is not None:
            centers, fields = data
            ratios = (angular(fields, self.inner, self.outer) / self.frequencies).max(1)
            if ratios.max() > 1:
                result["periodic"] = annulus(
                    prior.shape,
                    centers[ratios.argmax()],
                    self.inner - 1,
                    self.outer - 1,
                )
        strength, xy = slender(image, self.shade, self.residue)
        if strength > self.limit:
            points = cv.boxPoints(cv.minAreaRect(xy.astype("f")))
            result["thin"] = (
                cv.fillConvexPoly(
                    np.zeros(prior.shape, "B"), np.rint(points).astype("i"), 1
                )
                > 0
            )
        result["complete"] = result["small"] | result["periodic"] | result["thin"]
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    unusual: Unusual | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        return cls(
            base,
            Unusual.learn(base.base.shade, base.base.base.base.residue, images, valid),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.unusual is None
            else self.unusual.options(image, prior)["complete"]
        )
