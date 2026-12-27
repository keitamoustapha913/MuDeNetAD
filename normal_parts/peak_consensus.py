"""Ask the other reflection model to inspect a confident proposal at its source."""

from math import log

import numpy as np
import torch

from .context_calibration import CalibratedInspector, reliable
from .highlight_context import evaluate_context
from .luster import sums, votes


def candidate(scores, limits):
    column = 1 if all(n for _, _, n in limits) else 0
    cuts = [limit[column] for limit in limits]
    if any(mass <= cut for (mass, _), cut in zip(scores, cuts, strict=True)):
        return None
    leader = max(range(2), key=lambda i: scores[i][1])
    if scores[leader][1] <= log(2):
        return None
    return leader, cuts


def window(field, center):
    local = np.zeros_like(field)
    y, x = center
    area = np.s_[max(0, y - 20) : y + 21, max(0, x - 20) : x + 21]
    local[area] = field[area]
    return local


@torch.no_grad()
def confirm_at_peak(im, pair, scores):
    proposal = candidate(scores, pair.limits)
    if proposal is None:
        return None
    leader, cuts = proposal
    fields = [votes(im, m.model.base.nets)["average"] for m in pair.models]
    center = np.unravel_index(sums(fields[leader]).argmax(), fields[leader].shape)
    masks = []
    for field, model, cut in zip(fields, pair.models, cuts, strict=True):
        local = window(field, center)
        if local.sum(dtype=np.float64) <= cut:
            return None
        z, mask = evaluate_context(im, local, model.model.nets)
        if z is None or z.min() <= log(2):
            return None
        masks.append(mask)
    return masks[leader] if np.any(masks[0] & masks[1]) else None


class ConsensusInspector(CalibratedInspector):
    def predict(self, im):
        old = self.prior.predict(im)
        if old.any():
            return old
        masks, scores = self.model.evaluate(im)
        if reliable(scores, self.model.limits) and "limit_primary" in masks:
            return masks["limit_primary"]
        result = confirm_at_peak(im, self.model, scores)
        return old if result is None else result
