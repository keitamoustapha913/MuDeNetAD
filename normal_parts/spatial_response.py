"""Measure unexpected network activations against normal images at each position."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .dense_paste import channels, propose


@torch.no_grad()
def extract(model, image):
    x = channels(image)
    hidden = model.features(torch.from_numpy(x).permute(2, 0, 1)[None])
    field = model.head[1](hidden)[0, 0].numpy()

    def pool(a):
        return cv.resize(a, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)

    return field, pool(hidden[0].permute(1, 2, 0).numpy()), pool(x)


@dataclass
class NormalResponse:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, batch):
        mean = batch.mean(0)
        var = batch.var(0)
        # Stabilize nearly constant locations using the average within-position variance.
        return cls(mean, np.sqrt(var + var.mean((0, 1)) * 0.1 + 1e-6))

    def score(self, x, shift=False):
        if x.shape != self.mean.shape:
            raise ValueError("Inconsistent image geometry")
        if shift:
            # Break correspondence without changing the distribution of normal profiles.
            return np.roll(
                self.score(np.roll(x, -(len(x) // 2), axis=0)), len(x) // 2, axis=0
            )
        z = (x - self.mean) / self.scale
        return z if z.ndim == 2 else np.sqrt((z * z).mean(2))


def region(score, shape):
    smoothed = cv.GaussianBlur(score, (5, 5), 1)
    peak = smoothed.max()
    threshold = min(peak * 0.5, peak - 1e-5)
    _, labels = cv.connectedComponents(np.uint8(smoothed > threshold))
    mask = labels == labels.flat[smoothed.argmax()]
    return float(peak), cv.resize(
        mask.astype("uint8"), shape[::-1], interpolation=cv.INTER_NEAREST
    ) > 0


@dataclass
class SpatialResponse:
    model: object
    profiles: tuple
    limits: dict
    validation: list

    @classmethod
    def learn(cls, model, train, val):
        samples = [extract(model, im) for im in train]
        profiles = tuple(
            NormalResponse.fit(np.stack(batch)) for batch in zip(*samples, strict=True)
        )
        if not profiles:
            raise ValueError("Missing normal reference photographs")
        result = cls(model, profiles, {}, [])
        for im in val:
            peaks = {name: p for name, (p, _) in result.proposals(im).items()}
            result.validation.append(peaks)
            for name, peak in peaks.items():
                result.limits[name] = max(result.limits.get(name, -np.inf), peak)
        if not result.limits:
            raise ValueError("Missing validation photographs")
        return result

    def proposals(self, image):
        field, hidden, raw = extract(self.model, image)
        logits, activations, colors = self.profiles
        shape = image.shape[:2]
        return {
            "original": propose(field, shape),
            "logit": region(logits.score(field), shape),
            "shifted_logit": region(logits.score(field, shift=True), shape),
            "input": region(colors.score(raw), shape),
            "shifted": region(activations.score(hidden, shift=True), shape),
            "hidden": region(activations.score(hidden), shape),
        }

    def predict(self, image, *, joint=False):
        proposals = self.proposals(image)
        peak, mask = proposals["hidden"]
        limit = self.limits["hidden"]
        if joint:
            calibration = JointPeak.fit(self.validation)
            peak = calibration.score(proposals["original"][0], peak)
            limit = calibration.limit
        return mask if peak > limit else np.zeros_like(mask)


@dataclass
class JointPeak:
    """Combine two image-level peaks measured on the same validation photos."""

    center: np.ndarray
    scale: np.ndarray
    limit: float

    @classmethod
    def fit(cls, rows):
        peaks = np.array([[r["original"], r["hidden"]] for r in rows], dtype=float)
        if len(peaks) < 2 or not np.isfinite(peaks).all():
            raise ValueError("Need finite validation pairs")
        model = cls(peaks.mean(0), peaks.std(0).clip(1e-6), 0.0)
        model.limit = max(model.score(*pair) for pair in peaks)
        return model

    def score(self, original, hidden):
        return float(((np.array([original, hidden]) - self.center) / self.scale).mean())
