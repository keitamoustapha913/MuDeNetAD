"""Apply the same optional inspection stages to a new frame or saved mask."""

from dataclasses import dataclass

from context_disagreement_live import ConflictReview
from joint_inspector import JointReview
from normal_parts.data import load_normals
from surface_transfer_vote import SurfaceVote

SEEDS = (42, 7, 13, 29)


@dataclass
class SurfaceJoint:
    joint: JointReview
    conflict: ConflictReview
    surface: SurfaceVote | None

    @classmethod
    def fit(cls, roots, root, seed=42, seeds=SEEDS):
        joint = JointReview.fit(roots, root, seed)
        conflict = ConflictReview(root, seed)
        surface = SurfaceVote.fit(
            load_normals(root / "train/good"),
            load_normals(root / "validation/good"),
            seeds,
        )
        return cls(joint, conflict, surface)

    def stages(self, image, prior):
        base = self.joint.predict(image, prior)
        updated = self.conflict.predict(image, base) if base.any() else base
        result = (
            self.surface.predict(image, updated)
            if self.surface is not None and not updated.any()
            else updated
        )
        return updated, result

    def predict(self, image, prior):
        return self.stages(image, prior)[1]
