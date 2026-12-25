"""Measure single-landmark vacancy proposals independently of the primary detector."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .set_completion import unmatched
from .vacancy import Vacancy, ownership


def evaluate(root, seed, train, validation, detector, *, pixel_owner=False):
    def rows(images):
        return np.stack([np.column_stack(detector.locate(im)) for im in images])

    training_rows = rows(train)
    model = Vacancy.learn(
        train,
        validation,
        training_rows,
        rows(validation),
        getattr(detector, "radius", 3),
        seed,
        learn_owner=pixel_owner,
    )
    if model is None:
        return {"usable": False}
    if model.owner is not None:
        from .landmark_targets import correspondence
        from .pixel_owner import PixelOwner

        background = PixelOwner.learn(
            model.completion,
            correspondence(training_rows[:, :-1, :2]),
            seed,
            background_shape=train.shape[1:3],
            radius=getattr(detector, "radius", 3) * max(train.shape[1:3]) / 96,
        )
    result = {"usable": True, "limit": model.limit, "threshold": model.threshold}
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        paths = sorted((root / "test" / group).glob("*.png"))
        candidates = {}
        for path in paths:
            image = read(path)
            row = np.column_stack(detector.locate(image))
            if (row[:, 2] >= model.threshold).sum() != detector.count - 1:
                continue
            center, mask, evidence = model.observe(image, row)
            visible = row[:-2, :2]
            proposed = model.project(image.shape[:2], center, mask)
            y, x = np.ogrid[: image.shape[0], : image.shape[1]]
            radius = getattr(detector, "radius", 3) * max(image.shape[:2]) / 96
            disk = (x - center[0]) ** 2 + (y - center[1]) ** 2 <= radius**2
            truth = (
                np.zeros_like(proposed)
                if group == "good"
                else load_mask(root, group, path, proposed.shape)
            )

            def counts(m, truth=truth):
                return [int((m & truth).sum()), int(m.sum()), int(truth.sum())]

            match = unmatched(visible[None], model.completion.centers.numpy())[0]
            candidates[path.stem] = {
                "accepted": evidence < model.limit,
                "score": evidence,
                "disk": counts(disk),
                "footprint": counts(proposed),
                "ownership": counts(ownership(image.shape[:2], center, visible)),
                "matching": counts(ownership(image.shape[:2], match, visible)),
            }
            if model.owner is not None:
                shape = image.shape[:2]
                learned = model.owner.mask(shape, center, visible)
                centers = model.completion.centers.numpy()
                role = np.linalg.norm(centers - center, axis=1).argmin()
                other = np.delete(centers, role, axis=0)
                candidates[path.stem].update(
                    learned=counts(learned),
                    learned_match=counts(model.owner.mask(shape, match, visible)),
                    static=counts(ownership(shape, centers[role], other)),
                    learned_static=counts(
                        model.owner.mask(shape, centers[role], other)
                    ),
                    learned_footprint=counts(learned & proposed),
                    ownership_footprint=counts(
                        ownership(shape, center, visible) & proposed
                    ),
                    static_footprint=counts(
                        ownership(shape, centers[role], other) & proposed
                    ),
                    background=counts(background.mask(shape, center, visible)),
                )
        result[group] = {"images": len(paths), "candidates": candidates}
    return result


def run(root, seed, *, pixel_owner=False):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    detector = learn_landmarks(train, seed, refine=True)
    if detector is None:
        return {"usable": False}
    return evaluate(root, seed, train, validation, detector, pixel_owner=pixel_owner)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pixel-owner", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    print(json.dumps(run(args.root, args.seed, pixel_owner=args.pixel_owner)))
