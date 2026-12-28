"""Resolve apparent vacancies and duplicates with normal foreground exemplars."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .code_pixels import bins
from .landmark_support import field
from .registered_structure import predict as registered
from .repeat_surface import RepeatSurface
from .role_mass import shift


def islands(mask):
    _, labels, stats, centers = cv.connectedComponentsWithStats(np.uint8(mask))
    sizes = stats[:, cv.CC_STAT_AREA]
    return labels, sizes, centers, np.argsort(-sizes[1:]) + 1


def opened(mask):
    return (
        cv.morphologyEx(
            np.uint8(mask),
            cv.MORPH_OPEN,
            cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5)),
        )
        > 0
    )


def fill(mask):
    """Fraction of the minimum oriented rectangle occupied by this component."""
    points = cv.findNonZero(np.uint8(mask))
    if points is None:
        return 0.0
    w, h = cv.minAreaRect(points)[1]
    return float(mask.sum() / ((w + 1) * (h + 1)))


def contrast(template):
    # Penalize spill into the immediate surroundings of the learned silhouette.
    weights = 2 * template - cv.dilate(template, np.ones((13, 13), "uint8"))
    return weights / max(float(np.maximum(weights, 0).sum()), 1e-6)


def prototypes(images, table, count):
    # Align the major axes of isolated normal responses. Endpoint order is
    # ambiguous, so include both orientations in the matching bank.
    patches = []
    sizes = []
    for image in images[:: max(1, len(images) // 32)]:
        labels, area, centers, ids = islands(opened(field(table, image) > 0.8))
        sizes.append(np.pad(area[ids[:count]], (0, max(0, count - len(ids)))))
        patches.append((labels, centers, ids[:count]))
    typical = np.median(sizes)
    if typical <= 0:
        return None
    r = round(np.sqrt(typical) * 1.25)
    aligned = []
    fills = []
    for labels, centers, ids in patches:
        for i in ids:
            mask = np.uint8(labels == i)
            if not 0.85 * typical < mask.sum() < 1.15 * typical:
                continue
            fills.append(fill(mask))
            x, y = np.linalg.eigh(np.cov(np.nonzero(mask)[::-1]))[1][:, -1]
            rotation = np.float32([[x, y], [-y, x]])
            affine = np.column_stack((rotation, r - rotation @ centers[i]))
            aligned.append(
                cv.warpAffine(mask.astype("f"), affine, (2 * r + 1, 2 * r + 1))
            )
    if not aligned:
        return None
    mean = np.mean(aligned, axis=0)
    bank = [
        cv.warpAffine(mean, cv.getRotationMatrix2D((r, r), angle, 1), mean.shape)
        for angle in range(0, 360, 5)
    ]
    scores = np.sum(np.stack(aligned) * contrast(mean), axis=(1, 2))
    return (
        float(typical),
        bank,
        float(np.quantile(fills, 0.995)),
        float(np.quantile(scores, 0.01)),
    )


def match(mask, bank):
    r = bank[0].shape[0] // 2
    padded = np.pad(mask.astype("f"), r)
    best = -np.inf
    for template in bank:
        score = cv.matchTemplate(padded, contrast(template), cv.TM_CCORR)
        _, value, _, pos = cv.minMaxLoc(score)
        if value > best:
            best, center, chosen = value, pos, template
    x, y = center
    out = np.zeros_like(padded)
    out[y : y + 2 * r + 1, x : x + 2 * r + 1] = chosen
    return best, out[r:-r, r:-r]


def novelty(unseen, image):
    d = unseen[bins(image)]
    labels, area, _, _ = islands(d > 0)
    return (labels > 0) & (area[labels] >= 8)


@dataclass
class Material:
    table: np.ndarray
    mass: object
    typical: float
    bank: list
    max_fill: float
    min_score: float
    unseen: np.ndarray
    limit: int

    @classmethod
    def learn(cls, mass, train, val):
        count = len(mass.assignments["learned"].typical)
        shape = prototypes(train, mass.table, count)
        if shape is None:
            return None
        seen = np.zeros(32768, bool)
        for im in train:
            seen[bins(im)] = True
        unseen = ~seen
        limit = max(int(novelty(unseen, im).sum()) for im in val)
        return cls(mass.table, mass, *shape, unseen, limit)

    def refine(self, image, prior, structure=None):
        rare = novelty(self.unseen, image)
        if rare.sum() > max(self.limit, np.sqrt(self.typical)) and (
            not prior.any() or rare.sum() > self.typical * 0.05
        ):
            return rare
        if not prior.any():
            return prior
        core = field(self.table, image) > 0.8
        labels = shift(
            self.mass.assignments["learned"].labels, self.mass.frame.estimate(image)
        )
        # Change only a single disputed role. Multiple simultaneous changes
        # are evidence for the existing spatial composition model.
        amounts = np.bincount(labels[prior])
        active = np.flatnonzero(amounts[1:] > self.typical * 0.25) + 1
        if len(active) != 1:
            return prior
        support = labels == active[0]
        if (core & support).sum() > 2.5 * self.typical:
            return prior
        if prior.sum() > self.typical * 6:
            if (core & support).sum() <= self.typical * 0.3:
                return prior
            if structure is not None:
                erased = registered(structure, self.mass.frame, image)
                if erased is not None:
                    return erased
            return np.zeros_like(prior)
        return separate(
            core, prior, self.typical, self.bank, self.max_fill, self.min_score
        )


def separate(core, prior, typical, bank, max_fill, min_score):
    """Match one expected silhouette and keep unfamiliar neighboring material."""
    if (core & prior).sum() < 1.25 * typical:
        return prior
    ys, xs = np.nonzero(prior)
    region = np.s_[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    local = core[region] & prior[region]
    _, expected = match(opened(local), bank)
    rest = local & (expected < 0.15)
    clean = opened(rest)
    pieces, _, _, order = islands(clean)
    if not len(order):
        return prior
    score, _ = match(clean, bank)
    if score >= min_score and fill(pieces == order[0]) <= max_fill:
        return prior
    # Include weaker foreground responses next to the unexplained core.
    nearby = cv.dilate(np.uint8(rest), np.ones((7, 7), "uint8")) > 0
    residual = nearby & prior[region] & (expected < 0.15)
    labels, area, _, ids = islands(residual)
    out = np.zeros_like(prior)
    if len(ids):
        out[region] = (labels > 0) & (area[labels] > typical * 0.04)
    return out if out.any() else prior


@dataclass
class RepeatedMaterial:
    prior: RepeatSurface
    material: Material | None

    @classmethod
    def learn(cls, train, val, seed=42):
        prior = RepeatSurface.learn(train, val, seed)
        repeated = prior.prior.prior.scan.repeated
        return cls(
            prior, Material.learn(repeated.mass, train, val) if repeated else None
        )

    def masks(self, image):
        prior = self.prior.predict(image)
        return {
            "prior": prior,
            "material": self.material.refine(
                image, prior, self.prior.prior.prior.scan.repeated.structure
            )
            if self.material
            else prior,
        }

    def predict(self, image):
        return self.masks(image)["material"]
