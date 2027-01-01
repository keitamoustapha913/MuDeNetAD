"""Recheck a whole-region alarm after restoring a local texture candidate."""

import cv2 as cv
import numpy as np

from .material_patch import features, outlines, response
from .shared_blend import ReviewedBlend


def fraction(prior, mask):
    return float((prior & mask).sum() / max(1, mask.sum()))


class Repair:
    def __init__(self, model, train):
        self.model = model
        self.review = model.blend.review
        self.donors = train[np.linspace(0, len(train) - 1, 3, dtype=int)].copy()

    @classmethod
    def learn(cls, train, valid, seed):
        model = ReviewedBlend.learn(train, valid, seed)
        return cls(model, train) if model is not None else None

    def options(self, image, prior):
        regions = self.review.masks
        out = {}
        pair = self.model.blend.options(image).get("soft_net")
        if pair is not None:
            out["pair"] = pair
        original = self.review.predict(image)
        out["origin"] = original
        match = [j for j, m in enumerate(regions) if np.array_equal(m, prior)]
        if not match:
            return out, {}
        j = match[0]
        region, nets, limit = self.model.texture.parts[j]
        score = response(features(image), region, nets)
        peak = float(score.max())
        stats = {"single": j, "ratio": peak / max(float(limit), 1.0e-6)}
        if peak <= 0:
            return out, stats
        rough, grown, guarded = outlines(image, score, region)
        out.update(rough=rough, grown=grown, guarded=guarded)
        for key, local in [("rough", rough), ("guarded", guarded)]:
            if key == "guarded" and np.array_equal(local, rough):
                stats[key] = stats["rough"]
                continue
            replace = cv.dilate(local.astype("B"), np.ones((13, 13), "B")) > 0
            stats[key] = []
            for donor in self.donors:
                edited = image.copy()
                edited[replace] = donor[replace]
                stats[key].append(fraction(self.review.predict(edited), prior))
        return out, stats
