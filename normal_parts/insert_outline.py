"""Combine generated-surface predictions with learned recurring outlines."""

from dataclasses import dataclass

import cv2 as cv

from .extension_fit import ExtensionFit, align
from .textured_insert import Insert


@dataclass
class Outline:
    shape: ExtensionFit
    network: Insert

    @property
    def limits(self):
        return {"shape": self.shape.limits, "network": self.network.limits}

    @classmethod
    def learn(cls, train, val, table, seed):
        shape = ExtensionFit.learn(train, val, table)
        if shape is None:
            return None
        return cls(shape, Insert.learn(train, val, seed))

    def masks(self, image):
        proposal = self.network.masks(image).get("11_0")
        color = self.shape.masks(image).get("0.15_0.6_0.05")
        if proposal is None or not proposal.any():
            return (
                {"color": color, "joint": color, "prefer": color}
                if color is not None
                else {}
            )
        out = {"raw": proposal}
        if color is not None:
            out["color"] = color
        likelihood = self.shape.limits["area"]
        refined = proposal
        if 0.5 * likelihood < proposal.sum() < 1.5 * likelihood:
            fit = align(proposal, image, self.shape).get(0.15)
            if fit is not None and fit[2] > 0.65:
                projection = cv.warpAffine(self.shape.diff, fit[1], image.shape[1::-1])
                refined = proposal | (projection > 0.05 * self.shape.limits["contrast"])
        out["joint"] = refined
        out["prefer"] = color if color is not None else refined
        return out


@dataclass
class OutlineInspector:
    prior: object
    outline: Outline | None

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed):
        from .profile_inspector import ProfileInspector

        prior = ProfileInspector.learn(train, val, seed)
        base = prior.prior.tint
        if base is None:
            return cls(prior, None)
        shape = ExtensionFit(base.colors, base.body, base.diff, base.table, base.limits)
        return cls(prior, Outline(shape, Insert.learn(train, val, seed)))

    def predict(self, image):
        if self.outline is not None:
            candidate = self.outline.masks(image).get("prefer")
            if candidate is not None and candidate.any():
                return candidate
        return self.prior.predict(image)
