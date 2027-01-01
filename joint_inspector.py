"""Run inventory prediction followed by one shared learned outline correction."""

from dataclasses import dataclass

import torch

from boundary_affinity import examples, proposals, train
from learned_composition import Inspector
from partial_inventory import PartialReview


@dataclass
class JointReview:
    inventory: PartialReview
    boundary: torch.nn.Module

    @classmethod
    def fit(cls, roots, root, seed, *, boundary=None):
        if boundary is None:
            boundary = train(examples(roots, seed), seed)
        return cls(PartialReview.fit(root, seed), boundary)

    def predict(self, image, prior):
        if not prior.any():
            return prior
        mask = self.inventory.predict(image, prior)
        return proposals(self.boundary, image, mask, methods=("trim95",))["trim95"]


@dataclass
class JointInspector:
    inspector: Inspector
    review: JointReview

    @classmethod
    def fit(cls, scene, roots, root, seed, *, boundary=None):
        inspector = Inspector.fit(scene, root, seed)
        return cls(inspector, JointReview.fit(roots, root, seed, boundary=boundary))

    def predict(self, image):
        return self.review.predict(image, self.inspector.predict(image))
