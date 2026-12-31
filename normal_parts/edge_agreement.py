"""Review exterior gaps using agreement calibrated on healthy simulated cuts."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import site_recess as edge
from .data import load_normals, read
from .logical_scan_check import count
from .pose_shortfall import SEEDS
from .role_vacancy_check import GROUPS


def agreement(a, b):
    return float(2 * (a & b).sum() / max(1, a.sum() + b.sum()))


def views(model, image):
    options = model.options(image, np.zeros(image.shape[:2], bool))
    return options[0], options[-1]


def simulations(model, images, seed):
    rows = []
    for image, target in edge.notches(model, images, seed):
        median, learned = views(model, image)
        rows.append(
            [
                agreement(median, learned),
                agreement(median, target),
                agreement(learned, target),
            ]
        )
    return np.array(rows).reshape(-1, 3)


def threshold(rows):
    paired = rows[rows[:, 0] > 0, 0]
    return float(np.median(paired)) if len(paired) else None


def replacement_limit(rows):
    """Check that agreeing outlines also match the simulated missing material."""
    limit = threshold(rows)
    if limit is None or rows[rows[:, 0] >= limit, 2].mean() <= 0.85:
        return None
    return limit


def accept(nonempty, similarity, limit):
    return not nonempty or (limit is not None and similarity >= limit)


def merge(prior, median, learned):
    """Replace only prior components touching the shared evidence for an edge gap."""
    if not prior.any():
        return learned
    _, labels = cv.connectedComponents(prior.astype("B"))
    touched = np.unique(labels[median & learned & prior])
    return learned | (prior & ~np.isin(labels, touched))


def predict(model, image, prior, calibration):
    if model is None or not len(calibration):
        return prior
    limit = replacement_limit(calibration)
    median, learned = views(model, image)
    if learned.any() and accept(prior.any(), agreement(median, learned), limit):
        return merge(prior, median, learned)
    return prior


def record(root):
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    data = {}
    for seed in SEEDS:
        model = edge.Recess.learn(train, valid, seed)
        if model is None or not edge._stretches(model, valid[0].shape[:2])[1]:
            data[str(seed)] = None
            continue
        calibration = simulations(model, valid, 17)
        if not len(calibration):
            data[str(seed)] = None
            continue
        limit = threshold(calibration)
        audit = simulations(model, load_normals(root / "test/good"), 23)
        proposals = {}
        for group in GROUPS:
            for path in sorted((root / "test" / group).glob("*.png")):
                median, learned = views(model, read(path))
                if learned.any():
                    truth = (
                        np.zeros_like(learned)
                        if group == "good"
                        else load_mask(root, group, path, learned.shape)
                    )
                    proposals[group + "/" + path.stem] = [
                        count(learned, truth),
                        count(median, truth),
                        agreement(median, learned),
                    ]
        data[str(seed)] = {
            "limit": limit,
            "validation": calibration.tolist(),
            "audit": audit.tolist(),
            "proposals": proposals,
        }
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: record(r) for r in parser.parse_args().roots}, allow_nan=False
        )
    )
