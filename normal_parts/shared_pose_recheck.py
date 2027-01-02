"""Reevaluate component identity and position after an alignment correction."""

from dataclasses import dataclass

import numpy as np
import torch

from .shared_pose_anchor import Review, offset, shift
from .shared_variants import register


def reconcile(moved, checked):
    if moved is checked:
        return dict.fromkeys(("moved", "recheck", "subset"), moved)
    overlap = moved & checked
    return {
        "moved": moved,
        "recheck": checked if checked.any() else moved,
        "subset": overlap if overlap.any() else moved,
    }


@torch.no_grad()
def aligned(review, x, registration, prior, delta=None):
    if not prior.any():
        return reconcile(prior, prior)
    if delta is None:
        data = torch.from_numpy(x.transpose(2, 0, 1).copy())[None] / 255
        delta = offset(review.net(data))[0]
    if np.max(np.abs(delta)) <= review.limits[1]:
        return reconcile(prior, prior)
    scale = np.array(prior.shape) / x.shape[:2]
    moved = shift(prior, np.rint(delta * scale))
    if moved is prior:
        return reconcile(prior, prior)
    # A displacement of the object in the registered view is removed
    # before inference and added back when the mask is restored.
    checked = review.placements.registered(
        np.roll(x, -delta, (0, 1)),
        np.asarray(registration) - delta,
        np.zeros_like(prior),
    )["placed"]
    return reconcile(moved, checked)


def options(review, image, prior):
    if review is None or not prior.any():
        return reconcile(prior, prior)
    x, registration = register(image)
    placed = review.placements.registered(x, registration, np.zeros_like(prior))[
        "placed"
    ]
    if not np.array_equal(placed, prior):
        return reconcile(prior, prior)
    return aligned(review, x, registration, prior)


@dataclass
class Inspector:
    base: object
    review: Review | None

    @classmethod
    def attach(cls, base, images, valid, seed):
        return cls(base, Review.learn(images[:96], valid, seed))

    def predict(self, image):
        return options(self.review, image, self.base.predict(image))["recheck"]
