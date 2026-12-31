"""Measure sensitivity to context initialization on common healthy profiles."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .mark_context import SurfaceContext, rings
from .mark_contrast import proposals
from .mark_frame import MarkFrame
from .material_marks import discover

SEEDS = (42, 7, 97, 13, 0, 1, 2, 3, 4, 5, 6)


ADDITIONAL = (43, 44, 45, 46, 8, 9, 10, 11, 101, 102, 103, 104, 105)


def evaluate(scores, groups, inside, focus):
    """Count votes at the same point, including misplaced second warnings."""
    healthy = groups == "good"
    selected = groups == focus
    if not selected.any() or not (inside & selected).any():
        raise ValueError("Expected a candidate inside the selected defect")
    results = {}
    for size in (1, 3, 5):
        rows = []
        for ids in combinations(range(len(scores)), size):
            votes = (scores[list(ids)] > 1).sum(0) > size // 2
            rows.append(
                [
                    (votes & healthy).any(),
                    (votes & selected & inside).any(),
                    (votes & selected & ~inside).any(),
                ]
            )
        results[str(size)] = {
            "groups": len(rows),
            "healthy_alarm": sum(int(row[0]) for row in rows),
            "hit": sum(int(row[1]) for row in rows),
            "extra": sum(int(row[2]) for row in rows),
        }
    return results


def audit(root, focus, seeds=SEEDS):
    train = load_normals(root / "train/good")
    frame = MarkFrame.fit(train)
    train = frame.training(train)
    region = discover(train)
    if region is None:
        return None

    def profiles(images):
        return np.concatenate([rings(im, proposals(im, region)) for im in images])

    training = profiles(train)
    valid = profiles(
        frame.align(im)[0] for im in load_normals(root / "validation/good")
    )
    samples, groups, inside = [], [], []
    for group in ("good", "structural_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            aligned, turns = frame.align(image)
            hits = proposals(aligned, region)
            samples.append(rings(aligned, hits))
            if group == "good":
                groups.extend([group] * len(hits))
                inside.extend([False] * len(hits))
            else:
                mask = np.rot90(load_mask(root, group, path, image.shape[:2]), turns)
                groups.extend([path.stem] * len(hits))
                inside.extend(mask[y, x] for (x, y, _), _ in hits)
    features = np.concatenate(samples)
    scores = []
    for seed in seeds:
        model = SurfaceContext.fit(training, valid, seed)
        if model is None:
            raise ValueError(f"No calibrated model at seed {seed}")
        scores.append(model.scores(features) / model.limit)
    return evaluate(np.stack(scores), np.array(groups), np.array(inside), focus)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("focus")
    parser.add_argument("--additional", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            audit(args.root, args.focus, ADDITIONAL if args.additional else SEEDS),
            indent=2,
        )
    )
