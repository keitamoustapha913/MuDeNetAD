"""Extend a localized color warning when a learned material shift explains it."""

from dataclasses import dataclass

import numpy as np

from normal_parts import patch_address as address
from normal_parts import texture_occupancy as occupancy
from normal_parts.live_relationships import fit_boundary


@dataclass
class BoundaryReview:
    memory: object
    limit: float
    transition: object

    @classmethod
    def fit(cls, train, valid, seed):
        samples = np.stack([occupancy.texture(im) for im in train])
        region = occupancy.discover(samples)
        if region is None:
            return None
        transition = fit_boundary(samples, valid, region, seed)
        if transition is None:
            return None
        memory = address.PatchMemory(address.codes(im) for im in train)
        limit = 1.5 * max(float(memory.score(address.codes(im)).max()) for im in valid)
        return cls(memory, limit, transition)

    def color(self, image):
        field = self.memory.score(address.codes(image))
        peak = float(field.max())
        if peak > self.limit and peak >= 2:
            return address.outlines(field, image.shape[:2])[-1]
        return None

    def extend(self, image, patch):
        band = self.transition(image, np.zeros_like(patch))
        area = np.count_nonzero(patch)
        if np.count_nonzero(band) > area and 2 * np.count_nonzero(patch & band) > area:
            return patch | band
        return patch

    def predict(self, image, prior):
        if not prior.any():
            return prior
        patch = self.color(image)
        if patch is None or not np.array_equal(patch, prior):
            return prior
        return self.extend(image, prior)


def reviewed_scene(scene, train, valid, seed, reviewer=BoundaryReview):
    """Return a scene with the review inside the aligned inspection frame."""
    from dataclasses import replace

    if scene.composition is None:
        raise ValueError("A fitted composition model is required")
    review = reviewer.fit(train, valid, seed)
    if review is None:
        return scene
    checks = (*scene.composition.checks, review.predict)
    return replace(scene, composition=replace(scene.composition, checks=checks))


def fit_reviewed_scenes(roots, seed, reviewer=BoundaryReview):
    """Fit complete inspectors with no area archive or test inputs."""
    from normal_parts.data import load_normals
    from normal_parts.live_scene import fit_scenes

    for root, scene in zip(roots, fit_scenes(roots, seed), strict=True):
        yield reviewed_scene(
            scene,
            load_normals(root / "train/good"),
            load_normals(root / "validation/good"),
            seed,
            reviewer,
        )


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    import cv2 as cv
    import torch

    from normal_parts.live_evaluate import report
    from normal_parts.live_inventory_check import measure

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learned", action="store_true")
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    if len({root.name for root in args.roots}) != len(args.roots):
        parser.error("Use distinct collection names")
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    reviewer = BoundaryReview
    if args.learned:
        from material_evidence import LearnedReview

        reviewer = LearnedReview
    models = fit_reviewed_scenes(args.roots, args.seed, reviewer)
    rows = {
        root.name: measure(root, model)
        for root, model in zip(args.roots, models, strict=True)
    }
    print(json.dumps({"seed": args.seed, **report(rows)}, allow_nan=False))
