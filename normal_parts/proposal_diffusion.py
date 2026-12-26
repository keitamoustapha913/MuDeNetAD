"""Refine learned part projections by propagating agreement along similar pixels."""

import cv2 as cv
import numpy as np


def diffuse(image, neural, projection):
    union = neural | projection
    if np.array_equal(neural, projection):
        return union
    x, y, w, h = cv.boundingRect(union.astype("uint8"))
    roi = np.s_[max(y - 2, 0) : y + h + 2, max(x - 2, 0) : x + w + 2]
    frame = image[roi].astype("f")
    a, b = neural[roi], projection[roi]
    p = (a | b).astype("f")
    scale = np.maximum(1, frame.std(axis=(0, 1)) * 0.25)
    pairs = []
    total = np.zeros_like(p)
    for left, right in ((np.s_[1:, :], np.s_[:-1, :]), (np.s_[:, 1:], np.s_[:, :-1])):
        delta = (frame[left] - frame[right]) / scale
        weight = 1 / (1 + np.mean(delta**2, axis=2))
        total[left] += weight
        total[right] += weight
        pairs.append((left, right, weight))
    uncertain = a ^ b
    for _ in range(max(64, w, h)):
        z = np.zeros_like(p)
        for left, right, weight in pairs:
            z[left] += weight * p[right]
            z[right] += weight * p[left]
        p[uncertain] = (z / total)[uncertain]
    result = np.zeros_like(union)
    result[roi] = p > 0.5
    return result


class ProposalDiffusion:
    def __init__(self, enlarged):
        self.matcher = enlarged.matcher
        self.limits = enlarged.limits

    def masks(self, image):
        result = {}
        for score, mask, projection in self.matcher.proposals(image):
            if score <= max(self.matcher.limit, self.matcher.train_limit):
                continue
            union = mask | projection
            refined = diffuse(image, mask, projection)
            confirmed = supported(image, mask, projection)
            # Refine broad neural predictions while preserving more complete
            # projections when the network only sees a fragment.
            corrected = refined if mask.sum() > projection.sum() else union
            for name, region in (
                ("extended", union),
                ("common", mask & projection),
                ("projection", projection),
                ("diffuse", refined),
                ("trim", corrected),
                ("confirmed", union & confirmed),
                ("selected", corrected & confirmed),
            ):
                result[name] = result.get(name, False) | region
        return result


def supported(image, neural, projection):
    common = neural & projection
    if not common.any():
        return False
    if 2 * common.sum() >= projection.sum():
        return True
    width = int(np.sqrt(projection.sum()) / 3) | 1
    near = cv.dilate(projection.astype("uint8"), np.ones((width, width), np.uint8))
    outside = (near > 0) & ~projection
    if not outside.any():
        return True
    inside, rest, background = [
        np.median(image[m], axis=0) for m in (common, projection & ~neural, outside)
    ]
    return np.linalg.norm(rest - inside) <= np.linalg.norm(rest - background)


class BoundaryInspector:
    def __init__(self, prior):
        self.prior = prior
        self.route = prior.route
        self.stage = (
            ProposalDiffusion(prior.enlarged) if prior.enlarged is not None else None
        )

    @classmethod
    def learn(cls, train, val, seed):
        from .region_repair import RepairInspector

        return cls(RepairInspector.learn(train, val, seed))

    def predict(self, image):
        previous = self.prior.predict(image)
        if self.stage is None or not previous.any():
            return previous
        maps = self.stage.masks(image)
        if "extended" in maps and np.array_equal(previous, maps["extended"]):
            return maps["selected"]
        return previous
