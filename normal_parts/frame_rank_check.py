"""Check whether a learned frame follows a displaced detail on validation images."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .area_landmarks import learn_landmarks
from .atlas import detail, patch
from .data import load_normals, pose, translate
from .detector import displaced
from .landmark_inventory import LandmarkInventory
from .landmark_motion import learn_variant_detector


def shifts(image, center, motion, kind):
    """Offer the same two centers for an interior shift and a whole-view shift."""
    label = np.zeros(image.shape[:2], "uint8")
    patch(label, center, motion.half)[:] = motion.masks[kind]
    area = cv.dilate(label, np.ones((3, 3), "uint8"))
    background = cv.inpaint(image, area, 3, cv.INPAINT_TELEA)
    y, x = np.where(area)
    points = np.stack([x, y], 1)
    for fraction in (0.25, 0.5, 0.75, 1.0):
        distance = round(fraction * motion.radius)
        if not distance:
            continue
        for theta in np.arange(8) * np.pi / 4:
            delta = np.rint(distance * np.array([np.cos(theta), np.sin(theta)])).astype(
                int
            )
            if np.any(np.max(abs(points - center + delta), axis=0) >= motion.half):
                continue
            q = np.array(center) + delta
            if (q < motion.half).any() or (q + motion.half > image.shape[1::-1]).any():
                continue
            changed = background.copy()
            changed[y + delta[1], x + delta[0]] = image[y, x]
            yield distance, q, changed, translate(image, delta)


def control(model, validation):
    results = {}
    for i, motion in model.relative.items():
        atlas = model.atlases[i - 1]
        if motion.ranker is None:
            continue
        rows = {}
        for image in validation:
            im = translate(image, pose(image, model.template))
            codes, p = atlas.match(detail(im))
            for distance, q, changed, moved in shifts(im, p, motion, codes.argmax()):
                for key, scene in (("detail", changed), ("whole", moved)):
                    row = rows.setdefault(
                        f"{key}/{distance}",
                        dict.fromkeys(
                            (
                                "trials",
                                "rank_correct",
                                "template_correct",
                                "outside",
                                "rank_outside_correct",
                                "template_outside_correct",
                            ),
                            0,
                        ),
                    )
                    field = detail(scene)
                    sim = [
                        cv.matchTemplate(
                            patch(field, pt, motion.half),
                            motion.frame,
                            cv.TM_CCOEFF_NORMED,
                        )[0, 0]
                        for pt in (p, q)
                    ]
                    scores = motion.ranker.scores(scene, (p, q), motion)
                    outside = bool(displaced(atlas, q))
                    row["trials"] += 1
                    row["outside"] += int(outside)
                    for method, v in (("template", sim), ("rank", scores)):
                        hit = bool(v[1] > v[0]) == (key == "whole")
                        row[method + "_correct"] += int(hit)
                        row[method + "_outside_correct"] += int(hit and outside)
        results[str(i)] = rows
    return results


def check(root, seed):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    detector = learn_landmarks(train, seed, refine=True)
    inventory = LandmarkInventory.learn(detector, validation, fixed=True)
    model = learn_variant_detector(inventory, train, seed, rank_frames=True)
    return control(model, validation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7])
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    print(
        json.dumps({str(s): check(args.root, s) for s in args.seeds}, allow_nan=False)
    )
