"""Verify enlarged motifs by agreement between appearance and spatial support."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


def templates(prototypes):
    for proto in prototypes:
        _, support = cv.threshold(proto, 0, 1, cv.THRESH_OTSU)
        if support.mean() > 0.5:
            support = 1 - support
        for width in range(64, 171, 4):
            tile = cv.resize(proto, (width, width))
            tile = cv.copyMakeBorder(
                tile, 8, 8, 8, 8, cv.BORDER_CONSTANT, value=int(np.median(proto[:4]))
            )
            if tile.std() > 0:
                yield tile, support


def match(gray, mask, bank):
    x, y, w, h = cv.boundingRect(np.uint8(mask))
    cx, cy = x + w // 2, y + h // 2
    window = cv.getRectSubPix(gray, (224, 224), (cx, cy))
    best = None
    for tile, support in bank:
        response = cv.matchTemplate(window, tile, cv.TM_CCOEFF_NORMED)
        _, score, _, (u, v) = cv.minMaxLoc(response)
        if best is None or score > best[0]:
            best = (score, cx - 104 + u, cy - 104 + v, len(tile) - 16, support)
    if not best:
        return 0.0, np.zeros_like(mask)
    score, x, y, width, support = best
    projection = (
        cv.warpAffine(
            np.float32(support),
            np.float32([[width / len(support), 0, x], [0, width / len(support), y]]),
            gray.shape[::-1],
        )
        > 0.5
    )
    agreement = 2 * (mask & projection).sum() / max(1, mask.sum() + projection.sum())
    return float(score * agreement), projection


@dataclass
class ScaleMatch:
    scale: object
    bank: list
    limit: float
    train_limit: float = 0.0

    @classmethod
    def learn(cls, scale, types, train, val):
        model = cls(scale, list(templates(types.prototypes)), 0.0)
        model.limit = max(
            (score for im in val for score, _, _ in model.proposals(im)), default=0.0
        )
        model.train_limit = max(
            (score for im in train for score, _, _ in model.proposals(im)), default=0.0
        )
        return model

    def proposals(self, im):
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        labels, values = self.scale.fields(im)
        for i in np.flatnonzero(values > 0):
            mask = cv.resize(np.float32(labels == i), gray.shape[::-1]) > 0.5
            if mask.any():
                score, projection = match(gray, mask, self.bank)
                yield score, mask, projection

    def masks(self, im):
        selected = np.zeros(im.shape[:2], bool)
        guarded = selected.copy()
        extended = selected.copy()
        for score, mask, projection in self.proposals(im):
            if score > self.limit:
                selected |= mask
                if score > self.train_limit:
                    guarded |= mask
                    extended |= mask | projection
        return {"selected": selected, "guarded": guarded, "extended": extended}


@dataclass
class ScaleScan:
    """Apply the extra size check only when the normal fit finds mobile motifs."""

    prior: object
    matcher: ScaleMatch | None

    @classmethod
    def learn(cls, train, val, seed=42):
        from .mobile_repair import MobileRepair
        from .scale_transfer import ScaleTransfer

        prior = MobileRepair.learn(train, val, seed)
        if prior.scan.route != "mobile":
            return cls(prior, None)
        types = prior.scan.base.types
        scale = ScaleTransfer.learn(train, val, types, seed)
        if scale is None:
            return cls(prior, None)
        return cls(prior, ScaleMatch.learn(scale, types, train, val))

    def predict(self, image):
        before = self.prior.predict(image)
        if self.matcher is None:
            return before
        return before | self.matcher.masks(image)["guarded"]
