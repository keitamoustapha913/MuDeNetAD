"""Detect unusual cross sections, color changes and displaced attachments."""

from dataclasses import dataclass
from itertools import chain

import cv2 as cv
import numpy as np

from .linked import sample_strip
from .site_cross_section import Section, color, draw, usable
from .site_span_attachment import Attachment


def trace(image, bridge, link):
    a, b = link.boxes
    left = a[0] + a[2]
    right = b[0]
    length = right - left
    if (
        length < bridge.gap * 0.7
        or not 0.5 * bridge.width * length
        <= link.mask.sum()
        <= 1.3 * bridge.thick * length
    ):
        return None
    row = sample_strip(
        image[:, left:right], link.mask, link.color, max(2, round(bridge.width * 0.4))
    )
    if row is None or not usable(row[1]):
        return None
    return left, row[0], np.rint(row[1] * 255).astype(np.uint8)


def hue(obs):
    # Project away changes in brightness and saturation of the usual color.
    c = color(obs)
    direction = c - c.mean()
    z = obs.astype(np.float32) - obs.mean(2, keepdims=True)
    along = (z @ direction) / max(direction @ direction, 1.0)
    difference = np.linalg.norm(z - along[:, :, None] * direction, axis=2)
    width = obs.shape[1]
    score = cv.blur(difference, (3, width))
    score[: 2 * width] = score[-2 * width :] = 0
    return score, difference


def paint(out, left, path, score, difference):
    _, labels = cv.connectedComponents(
        (difference > 0.3 * score.max()).astype(np.uint8)
    )
    peak = labels[np.unravel_index(score.argmax(), score.shape)]
    if not peak:
        return
    x, y = np.nonzero(labels == peak)
    rows = np.rint(path[x]).astype(int) + y - score.shape[1] // 2
    out[rows.clip(0, len(out) - 1), left + x] = True


@dataclass
class SpanDetail:
    section: Section
    distance: float
    limits: np.ndarray

    @classmethod
    def learn(cls, bridge, train, validation, seed):
        distances = []

        def collect(images):
            strips = []
            for image in images:
                im = bridge.orient(image)
                link = Attachment.locate(im, bridge)
                if link is None:
                    continue
                distances.append(link.distance.max())
                row = trace(im, bridge, link)
                if row is not None:
                    strips.append(row[2])
            return strips

        a, b = collect(train), collect(validation)
        if not a or not b:
            return None
        section = Section.fit(bridge, a, b, seed)
        limits = np.zeros(len(section.centers))
        for obs in chain(a, b):
            j = section.group(obs)
            limits[j] = max(limits[j], hue(obs)[0].max())
        return cls(section, 1.5 * max(distances), 1.5 * limits)

    def predict(self, image, prior):
        if prior.any():
            return prior
        bridge = self.section.bridge
        im = bridge.orient(image)
        link = Attachment.locate(im, bridge)
        if link is None:
            return prior
        if link.distance.max() > self.distance:
            mask = link.outline(im, bridge)
            return mask.T if bridge.axis else mask
        row = trace(im, bridge, link)
        if row is None:
            return prior
        left, path, obs = row
        j = self.section.group(obs)
        scores = self.section.maps(obs) / self.section.limits[j, :, None, None].clip(
            min=1e-6
        )
        field = (scores[0] + scores[2]) / 2
        out = np.zeros_like(prior)
        oriented = out.T if bridge.axis else out
        if field.max() > 1.05:
            draw(oriented, left, path, obs, field)
        else:
            score, difference = hue(obs)
            if score.max() > self.limits[j]:
                paint(oriented, left, path, score, difference)
        return out
