"""Refine projected parts at visible edges and learn low-contrast insertions."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .gap_texture import GapTexture
from .mobile_wave import MobileWave, train
from .texture_residual import support


def border(gray, shape, sign):
    """Align the rim of a filled contour, penalizing displacement and scale drift."""
    x, y, w, h = cv.boundingRect(np.uint8(shape))
    size = max(w, h)
    if min(w, h) < 8:
        return shape > 0, 0.0
    pad = round(size * 0.42)
    im = cv.copyMakeBorder(gray, pad, pad, pad, pad, cv.BORDER_REPLICATE)[
        y : y + h + 2 * pad, x : x + w + 2 * pad
    ].astype("f")
    best = -np.inf
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))
    for scale in np.linspace(0.62, 1.36, 25):
        a = cv.resize(np.float32(shape[y : y + h, x : x + w]), None, fx=scale, fy=scale)
        a = np.pad(np.uint8(a > 0.5), 4)
        if np.any(np.array(a.shape) > im.shape) or not a.any():
            continue
        near = np.float32(a - cv.erode(a, kernel))
        far = np.float32(cv.dilate(a, kernel) - a)
        filt = (near / near.sum() - far / far.sum()) * sign
        response = cv.matchTemplate(im, filt, cv.TM_CCORR)
        yy, xx = np.indices(response.shape)
        penalty = (
            np.hypot(yy - (response.shape[0] - 1) / 2, xx - (response.shape[1] - 1) / 2)
            / size
        )
        score = response - 100 * penalty - 10 * abs(scale - 1)
        _, v, _, (u, r) = cv.minMaxLoc(score)
        if v > best:
            best = v
            box = (x - pad + u, y - pad + r)
            chosen = a
    if not np.isfinite(best):
        return shape > 0, 0.0
    result = (
        cv.warpAffine(
            chosen, np.float32([[1, 0, box[0]], [0, 1, box[1]]]), gray.shape[::-1]
        )
        > 0
    )
    return result, best


def refine(image, projection):
    """Let outer and inner contours change size independently."""
    contours, hierarchy = cv.findContours(
        np.uint8(projection), cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return projection
    top = max(range(len(contours)), key=lambda i: cv.contourArea(contours[i]))
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

    def fit(idx, sign):
        shape = cv.drawContours(np.zeros_like(gray), contours, idx, 1, -1)
        return border(gray, shape, sign)

    out, score = fit(top, 1)
    for i, c in enumerate(contours):
        if hierarchy[0, i, 3] == top and cv.contourArea(c) > 0.05 * cv.contourArea(
            contours[top]
        ):
            hole, confidence = fit(i, -1)
            score = max(score, confidence)
            out &= ~hole
    return out if score > 0.25 * gray.std() else np.zeros_like(projection)


def insertions(images, masks):
    points = [np.argwhere(m) for m in masks]
    available = np.flatnonzero([len(p) for p in points])
    if not len(available):
        return None

    def generate(_, dest, rng):
        i = available[rng.integers(len(available))]
        y, x = points[i][rng.integers(len(points[i]))]
        m = cv.getRotationMatrix2D(
            (float(x), float(y)), rng.uniform(0, 360), rng.uniform(0.6, 1.3)
        )
        m[:, 2] += rng.uniform(10, 86, 2) - [x, y]
        z = cv.warpAffine(images[i], m, (96, 96))
        mask = cv.warpAffine(masks[i].astype("f"), m, (96, 96))
        a = cv.GaussianBlur(mask, (7, 7), rng.uniform(0.5, 1.8))[:, :, None]
        opacity = rng.uniform(0.06, 0.38)
        light = rng.uniform(-42, 10)
        return np.uint8(
            np.clip(dest * (1 - a * opacity) + a * (opacity * z + light), 0, 255)
        ), mask

    return generate


def faint_model(logic, images, val, seed):
    if logic.route != "mobile":
        return None
    length = logic.base.length
    if length is None or length.surplus is None:
        return None
    box = cv.boundingRect(np.uint8(logic.base.region))
    x, y, w, h = box
    margin = round(2.5 * length.radius)
    if min(w, h) < 96 or min(w, h) <= 2 * margin:
        return None
    masks = [
        np.uint8(
            support(im, np.column_stack(logic.detector.locate(im)), length, local=True)
        )
        for im in images
    ]
    generate = insertions(images, masks)
    if generate is None:
        return None
    net = MobileWave()
    net.region = np.s_[
        (y + margin + 1) // 2 : (y + h - margin + 1) // 2,
        (x + margin + 1) // 2 : (x + w - margin + 1) // 2,
    ]
    with torch.random.fork_rng(devices=[]):
        net.net = train(images, box, seed, generate=generate)

    def responses(im):
        peak, _, logits = net.response(im)
        broad, _ = neighborhood(logits, net.region)
        return peak, broad

    net.limit, net.broad_limit = map(
        float,
        np.max([responses(im) for split in (images, val) for im in split], axis=0),
    )
    return net


def neighborhood(logits, region):
    """Average positive evidence over a wider neighborhood at half resolution."""
    field = cv.blur(np.maximum(logits, 0), (17, 17))
    interior = np.zeros_like(field)
    interior[region] = field[region]
    y, x = np.unravel_index(interior.argmax(), interior.shape)
    return float(interior[y, x]), (2 * x, 2 * y)


def broad_masks(net, image, response=None):
    _, _, logits = net.response(image) if response is None else response
    score, (x, y) = neighborhood(logits, net.region)
    blank = np.zeros(image.shape[:2], bool)
    if score <= net.broad_limit:
        return blank, blank

    def segment(cutoff):
        mask = net.segment(image, x, y, logits - cutoff - 1)
        return mask if mask is not None else blank

    return segment(score / 2), segment(0)


def faint_mask(net, image, response=None):
    score, (x, y), logits = net.response(image) if response is None else response
    if score > net.limit:
        # segment grows from the peak at a fixed logit cutoff of -1.
        # Shift the field so that cutoff corresponds to half the pooled peak.
        mask = net.segment(image, x, y, logits - score / 2 - 1)
        if mask is not None:
            return mask
    return np.zeros(image.shape[:2], bool)


def align(before, matcher, image):
    if matcher is None or not before.any():
        return before
    removed = np.zeros_like(before)
    added = removed.copy()
    for score, mask, projection in matcher.proposals(image):
        if score > max(matcher.limit, matcher.train_limit) and before[mask].all():
            removed |= mask
            added |= refine(image, projection)
    return (before & ~removed) | added


@dataclass
class PartContrast:
    prior: GapTexture
    faint: MobileWave | None

    @classmethod
    def learn(cls, train, val, seed=42):
        prior = GapTexture.learn(train, val, seed)
        return cls(prior, faint_model(prior.prior.logical, train, val, seed))

    def masks(self, image):
        before = self.prior.predict(image)
        scale = self.prior.prior.scale_scan
        edges = align(before, scale.matcher, image)
        faint = before
        broad = full = edges
        if not before.any() and self.faint is not None:
            response = self.faint.response(image)
            faint = faint_mask(self.faint, image, response)
            broad, full = broad_masks(self.faint, image, response)
        return {
            "prior": before,
            "edges": edges,
            "faint": faint,
            "joined": edges if before.any() else faint,
            "broad": broad,
            "full": full,
        }

    def predict(self, image):
        return self.masks(image)["full"]
