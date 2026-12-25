"""Find locally rare combinations of color, intensity and directional texture."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree


def features(image, width):
    b, g, r = cv.split(image.astype("f"))
    lum = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")

    def avg(a):
        return cv.blur(a, (width, width))[2::4, 2::4]

    def dev(a):
        return np.sqrt(np.maximum(0, avg(a * a) - avg(a) ** 2))

    high = lum - cv.GaussianBlur(lum, (7, 7), 1.5)
    low = lum - cv.GaussianBlur(lum, (19, 19), 4)
    u, v = cv.Sobel(lum, cv.CV_32F, 1, 0), cv.Sobel(lum, cv.CV_32F, 0, 1)
    coherence = np.hypot(avg(u * u - v * v), 2 * avg(u * v)) / (avg(u * u + v * v) + 10)
    return np.stack(
        [
            avg(lum) / 45,
            dev(lum) / 25,
            avg(b - g) / 5,
            avg(r - g) / 5,
            dev(b - r) / 5,
            dev(g - (b + r) / 2) / 3,
            np.log(1 + dev(high)) * 2,
            np.log(1 + dev(low)) * 2,
            coherence * 1.5,
        ],
        -1,
    )


@dataclass
class PatchDistribution:
    tree: cKDTree
    width: int
    limit: float

    @classmethod
    def learn(cls, train, val, seed, width=9):
        rng = np.random.default_rng(seed)
        bank = []
        for image in train:
            rows = features(image, width).reshape(-1, 9)
            bank.append(rows[rng.choice(len(rows), min(500, len(rows)), replace=False)])
        model = cls(cKDTree(np.vstack(bank)), width, 0.0)
        model.limit = max(float(model.score(im)[0].max()) for im in val)
        return model

    def score(self, image):
        d = self.tree.query(features(image, self.width), eps=0.4)[0].astype("f")
        return cv.blur(d, (5, 5)), d

    def masks(self, image):
        score, dist = self.score(image)
        outputs = {}
        for name, fraction in (("wide", 0.55), ("tight", 0.85)):
            _, labels = cv.connectedComponents(np.uint8(dist > self.limit * fraction))
            keep = np.unique(labels[score > self.limit])
            region = np.isin(labels, keep[keep != 0])
            outputs[name] = cv.resize(np.float32(region), image.shape[1::-1]) > 0.5
        return outputs, float(score.max())


def choose_area(old, proposed, peak, limit, rule):
    """Decide whether a local proposal can replace the earlier mask."""
    if not proposed:
        return False
    if rule == "fallback":
        return not old
    if rule == "first":
        return True
    if rule == "expand":
        return 0 < old < proposed and (proposed > 4 * old or peak > 2 * limit)
    if rule == "fragment":
        return 0 < old and proposed > 4 * old
    raise ValueError(f"Unknown rule {rule}")


def select(old, small, large, limits):
    """Expand a fragment or require comparable areas at both patch scales."""
    if not old:
        return "large_wide" if large["wide"] else "prior"
    if large["tight"] > 4 * old:
        return "large_tight"
    a, b = small["wide"], large["tight"]
    if (
        a > old
        and min(a, b) >= 0.85 * max(a, b)
        and small["peak"] > 2 * limits[0]
        and large["peak"] > 2 * limits[1]
    ):
        return "small_wide"
    return "prior"


@dataclass
class PatchPair:
    small: PatchDistribution
    large: PatchDistribution

    @classmethod
    def learn(cls, train, val, seed):
        return cls(*(PatchDistribution.learn(train, val, seed, w) for w in (9, 21)))

    def refine(self, image, prior):
        options = {"prior": prior}
        sizes = []
        for key, model in (("small", self.small), ("large", self.large)):
            masks, peak = model.masks(image)
            sizes.append({"peak": peak, **{k: int(m.sum()) for k, m in masks.items()}})
            options.update({key + "_" + k: m for k, m in masks.items()})
        return options[
            select(int(prior.sum()), *sizes, (self.small.limit, self.large.limit))
        ]
