"""Cross healthy training subsets with disjoint practice subsets."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_gap import discover, reduce_gray
from context_gap_vote import VoteReview, expand
from context_trial import intact, penalized, trial
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.warning_cache import score


def partitions(files):
    return [files[i::6] for i in range(6)]


def check(root, offset=2):
    if offset not in (0, 2):
        raise ValueError("Only training subsets zero and two are eligible")
    groups = partitions(sorted((root / "train/good").glob("*.png")))
    train = np.stack([reduce_gray(read(p)) for p in groups[offset]])
    threshold = discover(train)
    if threshold is None:
        return None
    valid = np.stack(
        [reduce_gray(read(p)) for p in sorted((root / "validation/good").glob("*.png"))]
    )
    models = []
    checks = {1: [], 3: []}
    practice = {i: [read(p) for p in groups[i]] for i in checks}
    for seed in (42, 7):
        model = VoteReview(train, valid, threshold, seed)
        models.append(model)
        for i, images in practice.items():
            checks[i].append((trial(model, images), intact(model, images), len(images)))
    choices = {i: penalized(values) for i, values in checks.items()}
    active = {(c[1], c[2]) for c in choices.values() if c}
    print(root.name, offset, choices, file=sys.stderr, flush=True)
    results = []
    for model in models:
        controls = intact(model, (read(p) for i in (4, 5) for p in groups[i]))
        decisions = {f"{name}_{radius}": {} for name, radius in sorted(active)}
        if active:
            for path in sorted((root / "test").glob("*/*.png")):
                image = read(path)
                masks = dict(model.options(image))
                for method, radius in active:
                    if method not in masks:
                        continue
                    group = path.parent.name
                    t = (
                        load_mask(root, group, path, image.shape[:2])
                        if group != "good"
                        else np.zeros(image.shape[:2], bool)
                    )
                    decisions[f"{method}_{radius}"][group + "/" + path.stem] = score(
                        expand(masks[method], radius), t
                    )
        results.append([model.limits, controls, decisions])
    return threshold, list(map(len, groups)), checks, choices, results


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for folder in sys.argv[2:]:
        root = Path(folder)
        print(
            json.dumps(
                [root.name, check(root, int(sys.argv[1]))],
                separators=(",", ":"),
                allow_nan=False,
            ),
            flush=True,
        )
