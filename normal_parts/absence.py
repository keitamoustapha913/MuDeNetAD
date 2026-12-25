"""Learn partial versus widespread loss of appearance evidence on normal parts."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .vacancy import descriptors

# The outer samples support interpolation. Only ranks 25 through 95 enter the MLP.
RANKS = (0, 10, 25, 50, 75, 90, 95, 99, 100)


def profile(values):
    return np.percentile(values, RANKS)


def logits(profiles):
    return torch.as_tensor(np.asarray(profiles), dtype=torch.float32).logit(eps=1e-5)


class Absence(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(5, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, samples, reference):
        return self.net((samples - reference).clamp(-1, 1)[:, 2:-2]).flatten()

    @classmethod
    def fit(cls, normal_sets, seed, steps=160):
        """Learn from groups of normal training profiles, with no product identifiers."""
        groups = [logits(group) for group in normal_sets]
        if not groups or any(
            x.ndim != 2 or x.shape[1] != len(RANKS) or not len(x) for x in groups
        ):
            raise ValueError("Expected nonempty sets of normal profiles")
        fields = torch.cat(groups)
        references = torch.cat([x.median(0).values.expand_as(x) for x in groups])
        ranks = torch.tensor(RANKS)
        q = ranks / 100
        grid = torch.linspace(0, 1, 101)
        j = torch.searchsorted(q, grid).clamp(1, len(q) - 1)
        w = (grid - q[j - 1]) / (q[j] - q[j - 1])
        fields = fields[:, j - 1] * (1 - w) + fields[:, j] * w
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = cls()
            opt = torch.optim.AdamW(model.parameters(), lr=0.01)
            for _ in range(steps):
                idx = torch.randint(len(fields), (128,))
                batch = fields[idx]
                fraction = torch.rand(len(batch), 1)
                shift = torch.rand(len(batch), 1) * 4 + 0.5
                weak = batch - shift
                partial = torch.where(torch.rand(batch.shape) < fraction, weak, batch)
                pairs = torch.cat([partial, weak]).sort().values[:, ranks]
                labels = torch.cat([torch.zeros_like(shift), torch.ones_like(shift)])
                prediction = model(pairs, references[idx].repeat(2, 1))
                loss = nn.functional.binary_cross_entropy_with_logits(
                    prediction, labels.flatten()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        return model.eval()

    @torch.no_grad()
    def score(self, profiles, calibration):
        """Positive logits favor widespread loss relative to target normal images."""
        return self(logits(profiles), logits(calibration).median(0).values).numpy()

    def propose(self, vacancy, image, row, calibration, *, detector=None):
        """Return a mask and missing-part decision for a single landmark deficit."""
        if (row[:, 2] >= vacancy.threshold).sum() != len(vacancy.masks) - 1:
            return None
        center, mask, values = vacancy.samples(image, row)
        missing = bool(self.score([profile(values)], calibration)[0] > 0)
        if (
            not missing
            and detector is not None
            and count_recovers(detector, image, vacancy.threshold)
        ):
            return None
        projected, visible = proposals(vacancy, image, center, mask)
        return (projected if missing else visible), missing


def visible_mask(field, footprint):
    """Choose the visible island with the largest overlap with the expected part."""
    _, labels = cv.connectedComponents(np.uint8(field > 0.5))
    counts = np.bincount(labels[footprint].ravel())
    if len(counts) < 2:
        return footprint
    return labels == 1 + counts[1:].argmax()


def proposals(model, image, center, mask):
    shape = image.shape[:2]
    projected = model.project(shape, center, mask)
    scores = cv.resize(model.score(descriptors(image)), shape[::-1])
    return projected, visible_mask(scores, projected)


def count_recovers(detector, image, threshold):
    """Check if suppressing neighbors erased a plausible part response."""
    _, strength = detector.locate(image, adjacent=True)
    return bool((strength >= threshold).sum() >= detector.count)
