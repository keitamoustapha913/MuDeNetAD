"""Recheck a nonempty joint warning using transfer models and local evidence."""

import numpy as np

from boundary_affinity import examples, proposals, train
from outline_correspondence import collect, fit, matches
from outline_edit import connected
from spill_spatial import field


class TransferEdit:
    def __init__(self, others, valid, context_net, seed):
        self.context = context_net
        self.cut = np.quantile(
            np.stack([field(context_net, im) for im in valid]), 0.99, axis=0
        ).astype("f")
        self.matcher = fit(
            np.concatenate([collect(r / "train/good", seed) for r in others]),
            seed,
            True,
        )
        self.boundary = train(examples(others, seed), seed)

    def options(self, image, prior):
        if not prior.any():
            return {}
        local = proposals(self.boundary, image, prior, methods=("strict",))["strict"]
        if np.array_equal(prior, local):
            return {}
        result = {"local": local}
        second = connected(field(self.context, image) - self.cut, prior)
        if second is None:
            return result
        revised = np.where(local == second, local, prior)
        if revised.any():
            result["vote"] = revised
            counts = [int(prior.sum()), int(second.sum()), int((prior & second).sum())]
            if matches(self.matcher, [counts])[0]:
                result["match"] = revised
        return result


def agree(prior, first, second):
    result = np.where(first == second, first, prior)
    return result if result.any() else prior


def variants(models, image, prior):
    if not prior.any():
        return {}
    if set(models) != {42, 7}:
        raise ValueError("Two distinct fits required")
    results = {}
    for seed, model in models.items():
        for method, mask in model.options(image, prior).items():
            results[f"{method}_{seed}"] = mask
    for method in ("local", "vote", "match"):
        if all(f"{method}_{s}" in results for s in models):
            results[method] = agree(
                prior, results[f"{method}_42"], results[f"{method}_7"]
            )
    return results


def fit_transfers(roots, root, valid, conflict):
    others = [r for r in roots if r != root]
    if len(others) != 4 or len(set(roots)) != 5 or len(roots) != 5:
        raise ValueError("Expected the target and four other collections")
    return {
        s: TransferEdit(others, valid, n, s)
        for s, (n, _) in zip((42, 7), conflict.model.models, strict=True)
    }


def apply_edit(prior, choices, method, direction="both"):
    if method not in {
        m + s for m in ("match", "vote", "local") for s in ("", "_42", "_7")
    }:
        raise ValueError("Unknown decision")
    candidate = choices.get(method, prior)
    if direction == "grow":
        return prior | candidate
    if direction == "trim":
        intersection = prior & candidate
        return intersection if intersection.any() else prior
    if direction == "both":
        return candidate
    raise ValueError("Unknown direction")


def asymmetric(prior, choices, suffix=""):
    """Use patch agreement for removals and additionally require a match to grow."""
    trimmed = apply_edit(prior, choices, "vote" + suffix, "trim")
    return trimmed | (apply_edit(prior, choices, "match" + suffix, "grow") & ~prior)
