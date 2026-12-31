"""Hold warning geometry fixed while moving material in healthy validation photos."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from material_boundary_review import BoundaryReview
from material_evidence import LearnedReview, MaterialEvidence
from normal_parts import material_transition as boundary
from normal_parts import texture_occupancy as occupancy
from normal_parts.data import load_normals


def probes(image, turn, inside, cut):
    # Reflect raw pixels across the training median, separately for both sides.
    oriented = np.rot90(image, turn)
    h, w = oriented.shape[:2]
    region = cv.resize(inside.astype("B"), (w, h), interpolation=cv.INTER_NEAREST) > 0
    edge = round((cut + 1) * h / len(inside))
    rows = np.arange(h)
    other = 2 * edge - 1 - rows
    paired = (
        region & region[other.clip(0, h - 1)] & ((other >= 0) & (other < h))[:, None]
    )
    for side in (rows < edge, rows >= edge):
        band = paired & side[:, None]
        y, x = np.where(band)
        if not len(y):
            continue
        patch = band & (np.arange(w)[None, :] <= np.quantile(x, 0.25))
        extra = band & ~patch
        if not patch.any() or not extra.any():
            continue
        changed = oriented.copy()
        changed[y, x] = oriented[other[y], x]
        yield np.rot90(changed, -turn), np.rot90(extra, -turn)


def audit(train, valid, seed):
    model = MaterialEvidence.fit(train, seed)
    if model is None:
        return None
    samples = np.stack([occupancy.texture(im) for im in train])
    turn, inside, _ = boundary.discover_axis(samples, occupancy.discover(samples))
    decisions = np.asarray(
        [
            [model.accepts(image, extra), model.accepts(changed, extra)]
            for image in valid
            for changed, extra in probes(image, turn, inside, model.center)
        ],
        dtype=bool,
    ).reshape(-1, 2)
    return {
        "pairs": len(decisions),
        "original_accepted": int(decisions[:, 0].sum()),
        "moved_accepted": int(decisions[:, 1].sum()),
        "both_correct": int((~decisions[:, 0] & decisions[:, 1]).sum()),
    }


def summarize(scores, probes):
    """Report conditional scores and include zero change on all other probes."""
    if not 0 <= len(scores) <= probes:
        raise ValueError("Invalid probe count")
    if not scores:
        return {
            "mean_joint": None,
            "improved": 0,
            "worse": 0,
            "mean_gain_all": 0.0 if probes else None,
        }
    values = np.asarray(scores)
    delta = values[:, 2] - values[:, 1]
    return {
        "mean_joint": values.mean(axis=0).tolist(),
        "improved": int((delta > 0).sum()),
        "worse": int((delta < 0).sum()),
        "mean_gain_all": float(delta.sum() / probes),
    }


def automatic(train, valid, seed):
    """Compare actual color and transition proposals on synthetic changes."""
    model = LearnedReview.fit(train, valid, seed)
    if model is None:
        return None
    samples = np.stack([occupancy.texture(im) for im in train])
    turn, inside, _ = boundary.discover_axis(samples, occupancy.discover(samples))
    counts = {"probes": 0, "transition": 0, "color": 0, "joint": 0}
    scores = []
    for image in valid:
        for changed, extra in probes(image, turn, inside, model.evidence.center):
            counts["probes"] += 1
            band = model.transition(changed, np.zeros_like(extra))
            patch = model.color(changed)
            counts["transition"] += int(band.any())
            counts["color"] += int(patch is not None)
            if patch is None or not band.any():
                continue
            counts["joint"] += 1
            rule = BoundaryReview.extend(model, changed, patch)
            learned = model.extend(changed, patch)
            actual = np.any(changed != image, axis=2)
            scores.append(
                [
                    float(200 * (mask & actual).sum() / (mask.sum() + actual.sum()))
                    for mask in (patch, rule, learned)
                ]
            )
    return {**counts, **summarize(scores, counts["probes"]), "joint_dice": scores}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--automatic", action="store_true")
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    evaluate = automatic if args.automatic else audit
    for root in args.roots:
        train = load_normals(root / "train/good")
        valid = load_normals(root / "validation/good")
        for seed in (42, 7):
            print(root.name, seed, json.dumps(evaluate(train, valid, seed)), flush=True)
        del train, valid
