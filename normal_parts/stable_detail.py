"""Find new contrast in areas whose detail is stable in normal views."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


def detail(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    return np.dstack([gray - cv.blur(gray, (n, n)) for n in (5, 15, 41)])


@dataclass
class StableDetail:
    mean: np.ndarray
    scale: np.ndarray
    limits: dict

    @classmethod
    def learn(cls, train, val):
        total = np.zeros(train.shape[1:], np.float64)
        squared = np.zeros_like(total)
        for im in train:
            d = detail(im)
            total += d
            squared += d * d
        mean = total / len(train)
        dev = np.sqrt(np.maximum(squared / len(train) - mean**2, 0)).astype("f")
        model = cls(mean.astype("f"), cv.dilate(dev, np.ones((3, 3), np.uint8)) + 2, {})
        maxima = np.stack([model.peaks(im) for im in val])
        model.limits = {
            str(q): np.quantile(maxima, q, axis=0).tolist() for q in (0.9, 0.98, 1.0)
        }
        return model

    def fields(self, image):
        z = np.abs(detail(image) - self.mean) / self.scale
        return [cv.blur(z[:, :, i], (w, w)) for i, w in enumerate((3, 5, 9))]

    def peaks(self, image):
        return [float(f.max()) for f in self.fields(image)]

    def masks(self, image):
        fields = self.fields(image)
        out = {}
        for q, limits in self.limits.items():
            mask = np.zeros(image.shape[:2], bool)
            for f, t in zip(fields, limits, strict=True):
                peaks = f > t
                if peaks.any():
                    _, labels = cv.connectedComponents(np.uint8(f > t / 2))
                    mask |= np.isin(labels, np.unique(labels[peaks]))
            out[q] = mask
        return out


def narrow(model, image, mask, detail):
    """Ask for independent local evidence before replacing a whole inventory alarm."""
    from .material_guard import inspect

    if not np.array_equal(mask, model.inventory.region):
        return mask
    complete, confidence, _, _, _ = inspect(model, image, mask)
    if not complete or confidence < model.inventory.net.limit:
        return mask
    proposal = detail.masks(image)["1.0"]
    return proposal if 0 < proposal.sum() < mask.sum() else mask


@dataclass
class DetailFallback:
    prior: object
    inventory_model: object
    detail: StableDetail | None
    composition: object = None

    @classmethod
    def learn(cls, train, val, seed, *, joint=None):
        from .role_rotation import RotationFallback

        prior = RotationFallback.learn(train, val, seed, joint=joint)
        composition = prior.prior.prior.prior.joint.composition
        if composition.route != "material":
            return cls(prior, None, None, composition)
        return cls(
            prior, composition.model, StableDetail.learn(train, val), composition
        )

    def predict(self, image):
        mask = self.prior.predict(image)
        if self.detail is None:
            return mask
        return narrow(self.inventory_model, image, mask, self.detail)
