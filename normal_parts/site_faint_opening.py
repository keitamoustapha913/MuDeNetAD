"""Look for overlooked low-contrast openings outside the assigned inventory."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .site_arc_gap import collect, polar
from .site_partial_component import candidates
from .site_radial_scale import fit, segment


def scan(im, m, radii, known):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    _, hi = radii
    img = cv.GaussianBlur(g, (5, 5), 1)
    gx = cv.Sobel(img, cv.CV_32F, 1, 0)
    gy = cv.Sobel(img, cv.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    yp, xp = np.where((mag > 22) & m.boundary)
    x = xp.astype("f")
    y = yp.astype("f")
    a = gx[yp, xp] / mag[yp, xp]
    b = gy[yp, xp] / mag[yp, xp]
    h, w = g.shape
    result = []
    step = max(1, round(hi / 7))
    for r in range(hi, hi + 4 * step, step):
        f = np.zeros_like(g, "f")
        xx = np.rint(x - r * a).astype(int)
        yy = np.rint(y - r * b).astype(int)
        ok = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
        np.add.at(f, (yy[ok], xx[ok]), 1)
        f = cv.GaussianBlur(f, (13, 13), 2.5)
        for p in known:
            cv.circle(f, tuple(p.astype(int)), int(1.5 * hi), 0.0, -1)
        _, v, _, pt = cv.minMaxLoc(f)
        result.append((v, pt, r))
    return max(result)


def coverage(profiles, r):
    outside = profiles[..., r + 2 : r + 6].mean(-1)
    inside = profiles[..., r - 6 : r - 2].mean(-1)
    return (outside - inside > 10).mean(-1)


@dataclass
class FaintOpening:
    radii: tuple
    limit: float
    minimum: float
    net: torch.nn.Module | None
    anchored: bool = False

    @classmethod
    def learn(cls, model, arc, train, validation, seed, method):
        if method not in ("learned", "direct", "anchored"):
            raise ValueError(method)
        if arc.radii[0] < 6 or arc.radii[0] + 6 > len(model.pattern) // 2:
            return None
        _, data = collect(train, model)
        minimum = float(np.quantile(coverage(data, arc.radii[0]), 0.01))
        net = fit(data, arc.radii, seed) if method != "direct" else None
        detector = cls(arc.radii, 0.0, minimum, net, method == "anchored")
        detector.limit = max(detector.locate(model, im)[0] for im in validation)
        return detector

    def locate(self, model, im):
        rows = candidates(model, [im])[0][0]
        known = rows[: model.population.count, 1:]
        return scan(im, model, self.radii, known)

    def predict(self, model, image, prior):
        strength, pt, r = self.locate(model, image)
        if strength <= self.limit:
            return prior
        point = np.array(pt)
        profiles = polar(image, point[None], 2 * (r + 7))[0]
        if coverage(profiles, r) < self.minimum:
            return prior
        mask = segment(
            image, point, self.net, self.radii, start=r if self.anchored else None
        )
        if not mask.any() or (mask & prior).any():
            return prior
        return mask
