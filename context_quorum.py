"""Combine independent gap detectors using spatial agreement."""

import cv2 as cv
import numpy as np

from context_gap_vote import expand


def predictions(model, image, choices):
    masks = dict(model.options(image))
    return {
        name: expand(masks[method], radius)
        for name, (_, method, radius) in choices.items()
        if method in masks
    }


def combine(masks):
    """Keep connected proposals supported by a shared core."""
    if len(masks) < 2:
        return {}
    votes = np.sum(masks, axis=0, dtype=np.uint8)
    _, labels = cv.connectedComponents((votes > 0).astype("uint8"))
    results = {}
    for q in range(2, 5):
        core = votes >= q
        if core.any():
            results[f"core{q}"] = core
            results[f"grow{q}"] = np.isin(labels, np.unique(labels[core]))
    return results


class QuorumReview:
    """Choose one check per training subset using its own practice photos."""

    def __init__(self, members):
        self.members = members

    @classmethod
    def learn(cls, images, validation, swap=False):
        from context_gap_vote import VoteReview
        from context_trial import intact, penalized, trial

        members = []
        for offset in (0, 2):
            practice = images[(3 - offset if swap else 1 + offset) :: 6]
            models = []
            checks = []
            for seed in (42, 7):
                model = VoteReview.learn(images[offset:], validation, seed)
                if model is None:
                    return None
                models.append(model)
                checks.append(
                    (trial(model, practice), intact(model, practice), len(practice))
                )
            choice = penalized(checks)
            if choice is None:
                return None
            members.extend((m, choice) for m in models)
        return cls(members)

    def refine(self, image, prior, strategy):
        if prior.any():
            return prior
        if strategy not in {
            f"{kind}{q}" for kind in ("core", "grow") for q in (2, 3, 4)
        }:
            raise ValueError("Unknown spatial vote")
        masks = [
            mask
            for model, choice in self.members
            for mask in predictions(model, image, {0: choice}).values()
        ]
        return combine(masks).get(strategy, prior)
