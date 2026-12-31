"""Check the exact prior mask before applying the learned vacancy correction."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from learned_composition import Inspector
from localization_metrics import load_mask
from normal_parts import live_layout, live_resume
from normal_parts.data import load_normals, read
from normal_parts.logical_scan_check import count
from paired_live import checked, identity, source
from vacant_area import Vacancy, train


def verify(folder, seed, roots, i, *, review_factory=None):
    roots = [r.resolve() for r in roots]
    tag, products = identity(roots, seed)
    if (folder / "identity").read_bytes() != tag:
        raise ValueError("Inputs changed")
    root = roots[i]
    reference = json.loads(checked(folder / f"product-{i}.json", tag))["rows"]
    prepared = []
    for j, r in enumerate(roots):
        path = folder / f"landmarks-{j}.npy"
        if not path.exists():
            raise ValueError("Missing training landmarks")
        coords = source(r, seed, path, tag)
        if i == j:
            print("Preparing", r.name, file=sys.stderr, flush=True)
            data = live_layout.prepare(r, seed)
            if not np.array_equal(data[1]["train"], coords):
                raise ValueError("Changed landmarks")
            prepared.append(data)
        else:
            prepared.append((None, {"train": coords}))
    print("Fitting", root.name, file=sys.stderr, flush=True)
    scene = live_resume.fit_one(roots, prepared, seed, i)
    model = Inspector.fit(scene, root, seed)
    del prepared
    print("Fitting review model", file=sys.stderr, flush=True)
    reviewer = (review_factory or fit_review)(root, seed)
    print("Inspecting", root.name, file=sys.stderr, flush=True)
    changes = {}
    for key in products[i]["keys"]:
        path = root / "test" / (key + ".png")
        image = read(path)
        prior = model.predict(image)
        updated = reviewer.predict(image, prior) if reviewer is not None else prior
        truth = (
            load_mask(root, path.parent.name, path, prior.shape)
            if path.parent.name != "good"
            else np.zeros_like(prior)
        )
        if list(count(prior, truth)) != reference[key][-1]:
            raise ValueError("Baseline changed " + key)
        if not np.array_equal(prior, updated):
            changes[key] = count(updated, truth)
    if identity(roots, seed)[0] != tag:
        raise ValueError("Inputs changed")
    return [root.name, seed, len(reference), changes]


def fit_review(root, seed):
    data = Vacancy.prepare(load_normals(root / "train/good"))
    if data is None:
        return None
    margin, rows = data
    return Vacancy(margin, train(rows, seed))


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    folder, seed, index, *roots = sys.argv[1:]
    print(
        json.dumps(
            verify(Path(folder), int(seed), list(map(Path, roots)), int(index)),
            allow_nan=False,
        )
    )
