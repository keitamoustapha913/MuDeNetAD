"""Estimate common motion from intact normal sets before predicting a missing part."""

import numpy as np
import torch
from scipy.stats import f

from .layout_prediction import LayoutPrediction
from .set_completion import hide_one


class RelativeCompletion:
    """Compare possible origins, one for each hypothesis about the missing part."""

    def __init__(self, slots, train, validation):
        self.slots = slots
        k = len(slots.centers)
        # Centroid variance in excess of training variation estimates camera jitter.
        base = torch.as_tensor(train.mean(1).var(0), dtype=torch.float32)
        total = torch.as_tensor(validation.mean(1).var(0), dtype=torch.float32)
        jitter = (total - base).clamp_min(0)
        # An uncertain missing point perturbs the visible mean by 1/(k-1).
        self.variance = base + 1 + slots.scale.square() / (k - 1) ** 2 + jitter
        self.gain = jitter / self.variance

    @torch.no_grad()
    def predict(self, visible):
        centers = self.slots.centers
        k = len(centers)
        expected = (centers.sum(0) - centers) / (k - 1)
        result = []
        for batch in torch.as_tensor(visible, dtype=torch.float32).split(128):
            offset = batch.mean(1)[:, None] - expected
            delta = offset * self.gain
            aligned = batch[:, None] - delta[:, :, None]
            logits, guesses = self.slots(aligned.flatten(0, 1))
            # Only use each alignment's prediction for its hypothesized role.
            roles = torch.arange(k)
            scores = logits.log_softmax(1).reshape(-1, k, k)[:, roles, roles]
            scores -= 0.5 * (offset.square() / self.variance).sum(2)
            positions = guesses.reshape(-1, k, k, 2)[:, roles, roles] + delta
            result.append((scores.softmax(1).unsqueeze(-1) * positions).sum(1))
        return torch.cat(result).numpy()


def motion_evidence(train, validation):
    """One-sided variance check with a Bonferroni correction for two axes."""
    if min(len(train), len(validation)) < 2:
        raise ValueError("Need at least two sets per split")
    base = train.mean(1).var(0, ddof=1)
    observed = validation.mean(1).var(0, ddof=1)
    threshold = f.isf(0.05 / 2, len(validation) - 1, len(train) - 1)
    return bool(np.any(observed > threshold * base))


def prediction_errors(model, relative, points):
    values = model.errors(points)
    visible, target = hide_one(points)
    values["relative"] = float(
        np.sqrt(np.mean(np.sum((relative.predict(visible) - target) ** 2, axis=1)))
    )
    return values


def calibrate(model, relative, train, validation):
    """Select a predictor without access to the evaluation split."""
    val = prediction_errors(model, relative, validation)
    previous = min(("slots", "pooled", "mean"), key=val.get)
    unguarded = min(val, key=val.get)
    moved = motion_evidence(train, validation)
    selected = unguarded if moved else previous
    return {
        "previous": previous,
        "unguarded": unguarded,
        "moved": moved,
        "selected": selected,
        "validation": val,
    }


def compare(model: LayoutPrediction, train, validation, good):
    """Select a predictor on intact calibration sets before scoring held deletions."""
    relative = RelativeCompletion(model.slots, train, validation)
    return {
        **calibrate(model, relative, train, validation),
        "test": prediction_errors(model, relative, good),
        "deletions": len(good) * train.shape[1],
    }
