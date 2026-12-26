"""Recover the extent of unusually colored objects using recurring normal silhouettes."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .color_distance import ColorCore, indices
from .component_completion import samples
from .landmark_support import field


def canonical(train, table):
    data = samples(train, table)
    if data is None:
        return None
    parts, scale, level = data
    r = round(32 / scale)
    if r < 10:
        return None
    views = []
    for i, center, axis, _, _ in parts[:: max(1, len(parts) // 480)]:
        mat = cv.getRotationMatrix2D(
            tuple(center), np.degrees(np.arctan2(axis[1], axis[0])), 1
        )
        mat[:, 2] += r - center
        views.append(
            cv.warpAffine(
                train[i], mat, (2 * r + 1, 2 * r + 1), borderMode=cv.BORDER_REFLECT
            )
        )
    images = np.stack(views)

    # Choose the orientation with greater axial contrast beyond the body.
    def contrast(x):
        profile = x[:, r - 3 : r + 4, round(1.45 * r) :].mean(3).max(1)
        side = x[:, r + 6 : r + 10, round(1.45 * r) :].mean((1, 3))
        return np.median(profile - side, 1)

    reverse = images[:, ::-1, ::-1]
    oriented = np.where(
        (contrast(images) > contrast(reverse))[:, None, None, None], images, reverse
    )
    ref = np.uint8(np.median(oriented, axis=0))
    body = field(table, ref) > level
    bg = np.median(ref[: r // 3], axis=(0, 1))
    diff = np.linalg.norm(ref.astype("f") - bg, axis=2)
    return body, diff, level


def project(mask, body, diff):
    size = len(body)
    r = size // 2
    y, x = np.where(mask)
    center = (round(x.mean()), round(y.mean()))
    crop = cv.getRectSubPix(mask.astype("f"), (size + 2 * r, size + 2 * r), center)
    best = None
    for angle in range(0, 360, 5):
        mat = cv.getRotationMatrix2D((r, r), angle, 1)
        target = cv.warpAffine(body.astype("f"), mat, (size, size))
        _, peak, _, pt = cv.minMaxLoc(cv.matchTemplate(crop, target, cv.TM_CCORR))
        quality = 2 * peak / (mask.sum() + target.sum())
        if best is None or quality > best[0]:
            best = (quality, mat, pt)
    quality, mat, pt = best
    mat[:, 2] += np.array(center) - 2 * r + pt
    expected = cv.warpAffine(diff, mat, mask.shape[::-1])
    return quality, expected


@dataclass
class TintedShape:
    colors: object
    body: np.ndarray
    diff: np.ndarray
    table: np.ndarray
    limits: dict

    @classmethod
    def learn(cls, train, val, table, colors=None):
        data = canonical(train, table)
        if data is None:
            return None
        body, diff, level = data
        if not body.any() or np.median(diff[body]) <= 0:
            return None
        return cls(
            colors or ColorCore.learn(train, val),
            body,
            diff,
            table,
            {
                "level": level,
                "area": int(body.sum()),
                "size": len(body),
                "contrast": float(np.median(diff[body])),
            },
        )

    def masks(self, image):
        d = self.colors.table[indices(image)]
        threshold = self.colors.limits["1.0"][0]
        if d.max() < threshold:
            return {}
        _, labels, stats, _ = cv.connectedComponentsWithStats(
            np.uint8(d > 0.25 * threshold)
        )
        area = self.limits["area"]
        out = {}
        for j in np.flatnonzero(
            (stats[:, 4] > 0.35 * area) & (stats[:, 4] < 1.5 * area)
        ):
            if not j:
                continue
            mask = labels == j
            score, expected = project(mask, self.body, self.diff)
            novel = field(self.table, image) <= self.limits["level"]
            for minimum in (0.6, 0.75, 0.85):
                if score < minimum:
                    continue
                for factor in (0.1, 0.2, 0.3):
                    name = f"{minimum}_{factor}"
                    prediction = mask | (expected > self.limits["contrast"] * factor)
                    out[name] = out.get(name, False) | prediction
                    if (prediction & ~novel).sum() < 0.25 * area:
                        out["mostly_" + name] = (
                            out.get("mostly_" + name, False) | prediction
                        )
                    if (prediction & ~novel).sum() < 0.1 * area:
                        out["distinct_" + name] = (
                            out.get("distinct_" + name, False) | prediction
                        )
        return out
