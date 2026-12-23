"""Normal-only component model for frontal, fixed-scale juice bottle images."""

from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.cluster.vq import kmeans2

from bottle_surface import (
    exposed_liquid,
    fit_neck,
    layer_mask,
    missing_ink,
    surface_evidence,
)

SIZE = (320, 640)


def read(path: Path):
    image = cv.imread(str(path))
    if image is None or image.shape[:2] != (1600, 800):
        raise ValueError(f"Expected a 1600x800 bottle photograph: {path}")
    return cv.resize(image, SIZE, interpolation=cv.INTER_AREA)


def register(image):
    # Align to the outer glass walls, independent of the label positions.
    profile = (image[285:565].max(2) > 30).mean(0)
    cols = np.flatnonzero(profile > 0.35)
    center = round((cols[0] + cols[-1]) / 2)
    return np.roll(image, 160 - center, axis=1), center - 160


def liquid(image):
    return np.median(image[425:458, 130:190], axis=(0, 1)).astype("f")


def ink(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    return np.maximum(cv.GaussianBlur(gray, (0, 0), 3) - gray, 0)


def locate(features, template, ymin, ymax):
    h, w = template.shape
    x0 = 160 - w // 2 - 30
    response = cv.matchTemplate(
        features[ymin - h // 2 : ymax + h // 2, x0 : x0 + w + 60],
        template,
        cv.TM_CCOEFF_NORMED,
    )
    _, score, _, (x, y) = cv.minMaxLoc(response)
    return score, x + 130, y + ymin


def crop(array, x, y, w, h):
    return array[y - h : y + h, x - w : x + w]


def prototype(images, w, h, ymin, ymax):
    # Bootstrap alignment from the high-contrast ink in one normal example.
    sample = images[0]
    region = sample[ymin:ymax, 160 - w : 160 + w]
    ys, xs = np.where(region > 45)
    x, y = round(xs.mean()) + 160 - w, round(ys.mean()) + ymin
    template = crop(sample, x, y, w, h)
    for _ in range(2):
        matches = [locate(im, template, ymin, ymax) for im in images]
        patches = [crop(im, x, y, w, h) for im, (_, x, y) in zip(images, matches)]
        template = np.median(patches, axis=0)
    return template


def fill(image):
    # Require sustained liquid colour to reject narrow specular highlights.
    profile = np.median(image[115:300, 137:183].astype("f"), axis=1)
    colored = (profile[:, 2] > 65) & (
        (profile[:, 2] - profile[:, 0] > 14) | (profile[:, 2] > 110)
    )
    starts = np.flatnonzero(
        np.convolve(colored.astype(int), np.ones(12), "valid") >= 10
    )
    return int(starts[0] + 117) if len(starts) else 300


def label_center(features, y):
    # Find parallel sides of the printed frame independently of its artwork.
    def midpoint(profile, center):
        candidates = np.arange(center - 25, center + 26)
        response = np.maximum.reduce(
            [profile[candidates - r] + profile[candidates + r] for r in (49, 50, 54)]
        )
        return candidates[response.argmax()]

    vertical = features[:, 130:190].mean(1)
    cy = midpoint(vertical, y)
    return np.array([midpoint(features[cy - 19 : cy + 19].mean(0), 160), cy])


def rotate(template, angle):
    h, w = template.shape
    matrix = cv.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    return cv.warpAffine(template, matrix, (w, h))


def local_range(patches):
    # Tolerate small residual registration errors and printing variation.
    kernel = np.ones((5, 5), "uint8")
    return (
        cv.erode(np.percentile(patches, 5, axis=0).astype("f"), kernel),
        cv.dilate(np.percentile(patches, 95, axis=0).astype("f"), kernel),
    )


def defect_map(image, limits):
    low, high = limits
    excess = np.maximum(np.maximum(low - image, image - high), 0).mean(2)
    return np.minimum(cv.blur(excess, (5, 5)) / 65, 1)


class BottleParts:
    def __init__(self, normal):
        images = [register(im)[0] for im in normal]
        colors = np.array([liquid(im) for im in images])
        self.centers, labels = kmeans2(colors, 3, minit="++", seed=42)
        features = [ink(im) for im in images]
        self.icons = [
            prototype(
                [f for f, lab in zip(features, labels) if lab == k], 28, 27, 316, 380
            )
            for k in range(3)
        ]
        self.text = prototype(features, 49, 13, 484, 542)
        self.level = int(np.median([fill(im) for im in images]))
        self.body = np.median(np.array([im.max(2) for im in images]), axis=0) > 35
        self.body[: self.level] = False
        self.body[600:] = False
        self.body = cv.morphologyEx(
            self.body.astype("uint8"), cv.MORPH_CLOSE, np.ones((21, 21), "uint8")
        ).astype(bool)
        matches = np.array([self.parts(f) for f in features])
        self.positions = np.median(matches[:, :, 1:], axis=0).round().astype(int)
        self.spread = np.max(abs(matches[:, :, 1:] - self.positions), axis=0).astype(
            int
        )
        # A peak sufficient to locate a part need not establish identity.
        # Only propagate a conflict across the liquid when the icon matches
        # at least as well as a normal example of that particular class.
        self.identity_floor = [matches[labels == k, 0, 0].min() for k in range(3)]
        self.cutoffs = matches[:, :, 0].min(axis=0) * 0.65
        offsets = np.array(
            [
                m[0, 1:] - label_center(f, int(m[0, 2]))
                for f, m in zip(features, matches)
            ]
        )
        self.icon_offsets = [np.median(offsets[labels == k], axis=0) for k in range(3)]
        self.surfaces = [
            fit_neck(
                [im[30:285, 90:230] for lab, im in zip(labels, images) if lab == k]
            )
            for k in range(3)
        ]
        self.print_limits = []
        self.neck_limits = []
        for k in range(3):
            members = np.where(labels == k)[0]
            self.print_limits.append(
                local_range(
                    [
                        crop(images[i], *matches[i, 0, 1:].astype(int), 50, 49)
                        for i in members
                    ]
                )
            )
            self.neck_limits.append(
                local_range(
                    [
                        im[115:230, 120:200]
                        for i, im in enumerate(images)
                        if labels[i] == k
                    ]
                )
            )
        self.text_limits = local_range(
            [crop(im, *m[1, 1:].astype(int), 49, 18) for im, m in zip(images, matches)]
        )
        self.normal = [
            np.median(
                [im for im, lab in zip(images, labels) if lab == k], axis=0
            ).astype("f")
            for k in range(3)
        ]

    def parts(self, features):
        return [
            max(locate(features, t, 240, 545) for t in self.icons),
            locate(features, self.text, 255, 555),
        ]

    def predict(self, image, relations=True, closed_set=False, *, surface=True):
        im, offset = register(image)
        f = ink(im)
        icons = [locate(f, t, 240, 545) for t in self.icons]
        icon = int(np.argmax([m[0] for m in icons]))
        top, bottom = icons[icon], locate(f, self.text, 255, 555)
        # Test for rotated artwork when the upright match is weak.
        angle = 0
        if top[0] < (self.identity_floor[icon] if surface else self.cutoffs[0]):
            best, angle, candidate = max(
                (locate(f, rotate(t, a), 295, 405), a, k)
                for k, t in enumerate(self.icons)
                for a in range(15, 360, 15)
            )
            minimum = (
                max(self.identity_floor[candidate] * 0.95, top[0] + 0.10)
                if surface
                else self.cutoffs[0]
            )
            if best[0] > minimum:
                top = best
            else:
                angle = 0
        color = liquid(im)
        juice = int(np.linalg.norm(self.centers - color, axis=1).argmin())
        empty = color.max() < 40
        yy, xx = np.indices(im.shape[:2])
        # Retain a continuous local appearance residual for defects that
        # leave the part relationships intact.
        residual = np.abs(im.astype("f") - self.normal[juice]).mean(2)
        score = 0.55 * np.minimum(cv.blur(residual, (7, 7)) / 100, 1)
        score[~self.body] *= 0.1
        score[self.body] += 0.04
        visible = self.body.copy()
        events = []
        if not empty:
            neck_score = defect_map(im[115:230, 120:200], self.neck_limits[juice])
            window = score[115:230, 120:200]
            np.maximum(window, neck_score, out=window)
        for j, (confidence, x, y) in enumerate([top, bottom]):
            cx, cy = self.positions[j]
            dx, dy = self.spread[j]
            w, h = 54, (53 if j == 0 else 24)
            expected = (abs(xx - cx) <= w + dx) & (abs(yy - cy) <= h + dy)
            if confidence < self.cutoffs[j]:
                if j == 0 and np.median(im[325:373, 130:190, 2]) > 220:
                    score[(xx - cx) ** 2 + (yy - cy) ** 2 < 25**2] = 0.95
                    visible[expected] = False
                else:
                    score[expected] = 0.9
                events.append(f"missing{j}")
                continue
            actual = (abs(xx - x) <= w) & (abs(yy - y) <= h)
            visible[actual] = False
            if j == 0 and angle:
                theta = np.deg2rad(angle)
                u = (xx - x) * np.cos(theta) - (yy - y) * np.sin(theta)
                v = (xx - x) * np.sin(theta) + (yy - y) * np.cos(theta)
                if not surface:
                    score[(abs(u) <= w) & (abs(v) <= h)] = 1
                elif angle == 180:
                    # Half-turns preserve the footprint of a rectangular
                    # label. Localize the reversed artwork in this case.
                    score[(xx - x) ** 2 + (yy - y) ** 2 < 21**2] = 1
                else:
                    score[((abs(u) <= w) & (abs(v) <= h)) | actual] = 1
                events.append("rotated")
            elif abs(y - cy) > dy + 6:
                score[expected | actual] = 0.95
                events.append(f"moved{j}")
            else:
                if j == 0:
                    px, py = label_center(f, y) + self.icon_offsets[icon]
                    if np.hypot(x - px, y - py) > 10:
                        score[
                            ((xx - x) ** 2 + (yy - y) ** 2 < 21**2)
                            | ((xx - px) ** 2 + (yy - py) ** 2 < 21**2)
                        ] = 0.95
                        events.append("displaced_icon")
                limits = self.print_limits[icon] if j == 0 else self.text_limits
                height, width = np.array(limits[0].shape[:2]) // 2
                patch = crop(im, x, y, width, height)
                window = crop(score, x, y, width, height)
                # Use separate scales for paper and glass. The upper and
                # lower print tolerances exceed the maximum responses
                # measured on the normal validation split.
                tolerance = 0.20 if j == 0 else 0.15
                response = defect_map(patch, limits)
                if surface:
                    response = np.minimum(response * (0.625 / tolerance), 1)
                    response = cv.morphologyEx(
                        response, cv.MORPH_CLOSE, np.ones((7, 7), "uint8")
                    )
                np.maximum(window, response, out=window)
        if surface and not events and not empty:
            _, tx, ty = bottom
            region = crop(score, tx, ty, 49, 13)
            np.maximum(
                region, missing_ink(crop(f, tx, ty, 49, 13), self.text), out=region
            )
            np.maximum(
                score,
                exposed_liquid(
                    im, self.normal[juice], max(415, top[2] + 58), min(462, ty - 28)
                ),
                out=score,
            )
        level = fill(im)
        neck = np.median(im[181:215, 140:180], axis=(0, 1))
        normal_neck = np.median(self.normal[juice][181:215, 140:180], axis=(0, 1))
        if empty:
            score[visible] = 1
            events.append("empty")
        elif (
            not events
            and level < self.level + 12
            and np.linalg.norm(neck - normal_neck) > 65
        ):
            if np.linalg.norm(color - self.centers[juice]) > 35:
                region = visible.copy()
                if surface:
                    region &= yy <= bottom[2] + 24 + int(self.spread[1, 1])
            elif surface:
                region = layer_mask(im, self.normal[juice], visible, top)
            else:
                region = visible & (yy < top[2] - 53)
            score[region] = 0.95
            events.append("color")
        elif relations and not events and icon != juice and top[0] >= self.cutoffs[0]:
            if closed_set or top[0] >= self.identity_floor[icon]:
                score[visible] = 1
                events.append("mismatch")
            else:
                events.append("unknown_icon")
            score[(xx - top[1]) ** 2 + (yy - top[2]) ** 2 < 22**2] = 1
        elif abs(level - self.level) > 10:
            band = (yy >= min(level, self.level)) & (yy < max(level, self.level))
            # A broad level shift spans the neck. A narrow bright object
            # crossing the meniscus should retain only its local response.
            if level < self.level:
                liquid_band = im[level : self.level, 128:192, 2].astype("f")
                filled = (liquid_band > 0.65 * normal_neck[2]).mean()
                if filled < 0.65:
                    band[:] = False
            score[band & (visible | ((yy < self.level) & (abs(xx - 160) < 42)))] = 1
            if band.any():
                events.append("fill")
        if surface and (not events or events == ["fill"]):
            window = score[30:285, 90:230]
            anomaly = surface_evidence(im[30:285, 90:230], self.surfaces[juice])
            if (
                events == ["fill"]
                and level < self.level
                and (anomaly[:85] > 0.625).sum() > 150
            ):
                events[:] = ["rim_obstruction"]
                window[:] = 0
            np.maximum(window, anomaly, out=window)
        return np.roll(score, offset, axis=1), (events, top, bottom, juice, icon, level)
