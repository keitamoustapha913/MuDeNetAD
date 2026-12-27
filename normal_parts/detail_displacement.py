"""Confirm learned missing detail against the weakest nearby match in normal views."""

import cv2 as cv
import numpy as np

from .fixed_detail import FixedDetail, mass, planes


def bounds(x):
    kernel = np.ones((9, 9), "uint8")
    return cv.dilate(x, kernel), cv.erode(x, kernel)


def nearby(train, ref):
    positive = ref[:, :, 1] > 0
    low = np.full(positive.shape, np.inf, "f")
    for x in train:
        a, b = bounds(x[:, :, 1])
        np.minimum(low, np.where(positive, a, -b), out=low)
    return low


class Displacement(FixedDetail):
    def __init__(self, ref, net, val, low):
        self.low = low
        super().__init__(ref, net, val)

    def maps(self, im):
        result = super().maps(im)
        c = planes(im)[:, :, 1]
        a, b = bounds(c)
        drop = self.low - np.where(self.ref[:, :, 1] > 0, a, -b)
        strong = (self.low > 0) & self.valid
        result["absent"] = mass(np.where(strong, drop, 0))
        result["half"] = mass(np.where(strong, drop - self.low * 0.5, 0))
        return result

    def predict(self, im):
        opts = super().predict(im)
        if "learned" in opts:
            for name in ("absent", "half"):
                if name not in opts:
                    continue
                region = opts[name]
                labels = cv.connectedComponents(np.uint8(region))[1]
                ids = np.unique(labels[opts["learned"]])
                joint = np.isin(labels, ids[ids > 0])
                if joint.any():
                    opts[name + "_confirmed"] = joint
                    opts[name + "_expanded"] = (
                        cv.dilate(np.uint8(joint), np.ones((5, 5), "uint8")) > 0
                    )
                    opts[name + "_core"] = opts["learned"] & region
        return opts


def prefer_detail(deficit):
    """Preserve the expected footprint when a missing quantity was detected."""
    return deficit is not True


class DetailInspector:
    def __init__(self, vocabulary, quantity, detail):
        self.vocabulary = vocabulary
        self.quantity = quantity
        self.detail = detail

    def predict(self, im):
        from .fine_quantities import encode, inputs

        x = encode(self.vocabulary, inputs(im, 64)[None], False)[0]
        masks, signs = self.quantity.maps(x, im.shape[:2])
        if prefer_detail(signs.get("base")):
            replacement = self.detail.predict(im).get("absent_expanded")
            if replacement is not None:
                return replacement
        return masks.get("base_signed", np.zeros(im.shape[:2], bool))
