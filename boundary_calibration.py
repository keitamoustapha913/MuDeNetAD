"""Estimate a safe edit threshold from intact marks on normal product images."""

import numpy as np

from boundary_affinity import proposals
from boundary_fading import pairs
from boundary_utility import decide, describe


def thresholds(scores):
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or not np.all((values >= 0) & (values <= 1)):
        raise ValueError("Expected finite probabilities")
    if len(values) == 0:
        return 1.0, 1.0
    return tuple(float(x) for x in np.quantile(values, [0.95, 1], method="higher"))


def calibrate(root, net, decision, seed):
    scores = [
        decide(decision, features)
        for method, features, _ in pairs([root], net, seed)
        if method == "faded"
    ]
    return len(scores), *thresholds(scores)


def review(net, decision, levels, image, mask):
    trim = proposals(net, image, mask, methods=("trim95",))["trim95"]
    if np.array_equal(mask, trim):
        return dict.fromkeys(levels, mask)
    score = decide(decision, describe(image, mask, trim))
    return {
        name: trim if score > threshold else mask for name, threshold in levels.items()
    }
