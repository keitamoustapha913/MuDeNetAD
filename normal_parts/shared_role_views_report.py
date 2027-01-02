"""Compare representations on the same proposed inventories, before mask fusion."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import shared_roles as roles
from .data import load_normals, read


def holdout(name, train, valid, seed):
    """Check role counts without using the final half of complete validation sets."""
    calibration = {key: bank[: len(bank) // 2] for key, bank in valid.items()}
    view, tree = roles.learn_view(train, calibration, seed)
    held = valid[view][len(calibration[view]) :]
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(held.reshape(-1, held.shape[-1])).reshape(held.shape)

    def alarms(bank):
        return sum(int(roles.detect(tree, row, conf=False).any()) for row in bank)

    return f"{seed} {name} held {view} {len(held)} {alarms(held)} {alarms(shuffled)}"


def audit(name, train, valid, test, labels, seed):
    def combined(bank):
        return np.concatenate([bank[k] for k in roles.VIEWS], axis=-1)

    trees = {}
    labels = np.asarray(labels)
    for view in (*roles.VIEWS, "combined"):
        x, v, t = [
            combined(bank) if view == "combined" else bank[view]
            for bank in (train, valid, test)
        ]
        tree = roles.grow(x, v, seed)
        trees[view] = tree
        warnings = np.array([roles.detect(tree, row).any() for row in t])
        counts = ",".join(map(str, sorted(roles.leaves(tree))))
        groups = ["good", "logical_anomalies", "structural_anomalies"]
        alarms = " ".join(
            str(np.count_nonzero(warnings & (labels == label))) for label in groups
        )
        yield f"{seed} {name} {view} {len(x)} {len(v)} {len(t)} {counts} {alarms}"
    yield f"{seed} {name} selected {roles.choose(trees)}"
    yield holdout(name, train, valid, seed)


def measure(root, seed):
    train, valid = [
        load_normals(root / split / "good") for split in ("train", "validation")
    ]
    model = roles.Roles.learn(train, valid, seed)
    if model is None:
        yield f"{seed} {root.name} inactive"
        return
    sources = [
        (roles.fixed_frames, (cell, params)) for cell, params, _, _ in model.fixed
    ]
    if model.mobile is not None:
        sources.append((roles.mobile_frames, model.mobile[:2]))
    for locate, args in sources:
        x, v = [
            roles.complete(
                group, locate, args, require_all=locate is roles.fixed_frames
            )
            for group in (train, valid)
        ]
        labels = []
        test = {key: [] for key in roles.VIEWS}
        for path in sorted(root.glob("test/*/*.png")):
            image = read(path)
            frames = locate(image, *args)
            if frames is None:
                continue
            labels.append(path.parent.name)
            for view in roles.VIEWS:
                test[view].append(roles.measurements(image, frames, view))
        if not labels:
            yield f"{seed} {root.name} no complete test sets"
            continue
        yield from audit(
            root.name, x, v, {k: np.stack(a) for k, a in test.items()}, labels, seed
        )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[2:]):
        for line in measure(root, int(sys.argv[1])):
            print(line, flush=True)
