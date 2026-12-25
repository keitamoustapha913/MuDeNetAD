"""Estimate the upper tail of intact patch responses from normal images."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .patch_agreement import PatchAgreement, refine


def levels(train, held):
    scores = np.concatenate([train, held])
    maximum = scores.max(axis=0)
    # Model the variation of maxima across validation-sized blocks.
    groups = np.array_split(scores, max(1, len(scores) // len(held)))
    peaks = np.stack([g.max(0) for g in groups])
    return {
        "held": held.max(0),
        "all": maximum,
        "tail": np.maximum(maximum, peaks.mean(0) + 3 * peaks.std(0)),
    }


def complete(field):
    # Three cells for the outer context ring and three for the pooling radius.
    interior = np.full_like(field, -np.inf)
    interior[6:-6, 6:-6] = field[6:-6, 6:-6]
    return interior


@dataclass
class Calibration:
    agreement: PatchAgreement
    limits: dict
    names = ("local", "location", "average", "z1", "z7", "interior")

    @classmethod
    def learn(cls, train, val, seed):
        model = PatchAgreement.learn(train, val, seed)

        def peaks(images):
            out = []
            for im in images:
                scores = model.fields(im)
                scores["interior_7"] = complete(scores["average_7"])
                out.append([scores[name + "_7"].max() for name in cls.names])
            return np.array(out, dtype=float)

        limits = levels(peaks(train), peaks(val))
        calibrated = {
            f"{name}_{rule}": float(value)
            for rule, values in limits.items()
            for name, value in zip(cls.names, values, strict=True)
        }
        for rule in limits:
            calibrated["guard_" + rule] = calibrated["average_" + rule]
        return cls(model, calibrated)

    def masks(self, image):
        scores = self.agreement.fields(image)
        shape = image.shape[:2]
        out = {}
        for key, limit in self.limits.items():
            name = key.split("_")[0]
            if name in {"guard", "interior"}:
                m = refine(scores["average_1"], complete(scores["average_7"]), limit)
            else:
                m = refine(scores[name + "_1"], scores[name + "_7"], limit)
            if m:
                out[key] = cv.resize(m["positive"].astype("f"), shape[::-1]) > 0.5
        return out


@dataclass
class AgreementContext:
    """Apply the identical patch check to any unmarked product."""

    prior: object
    agreement: Calibration

    @classmethod
    def learn(cls, train, val, seed=42):
        from .axis_consensus import ConsensusContext

        return cls(
            ConsensusContext.learn(train, val, seed),
            Calibration.learn(train, val, seed),
        )

    def predict(self, image):
        mask = self.prior.predict(image)
        if mask.any():
            return mask
        return self.agreement.masks(image).get("guard_tail", mask)
