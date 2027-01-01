"""Combine the joint inspector with mutually exclusive reviews on new photographs."""

from dataclasses import dataclass

from context_disagreement_live import ConflictReview
from curved_consensus import Consensus
from joint_inspector import JointInspector
from normal_parts.data import load_normals


@dataclass
class SurfaceInspector:
    joint: JointInspector
    conflict: ConflictReview
    surface: Consensus

    @classmethod
    def fit(cls, scene, roots, root, seed, *, boundary=None):
        joint = JointInspector.fit(scene, roots, root, seed, boundary=boundary)
        conflict = ConflictReview(root, seed)
        surface = Consensus(
            load_normals(root / "train/good"), load_normals(root / "validation/good")
        )
        return cls(joint, conflict, surface)

    def predict(self, image):
        prior = self.joint.predict(image)
        review = self.conflict if prior.any() else self.surface
        return review.predict(image, prior)
