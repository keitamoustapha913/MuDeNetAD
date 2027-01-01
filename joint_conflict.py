"""Measure whether a disjoint second opinion survives inventory and boundary review."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from boundary_affinity import examples, proposals, train
from completion_check import inspect_archive
from context_disagreement_live import ConflictReview
from partial_inventory import PartialReview


def predict(image, prior, inventory, conflict, networks):
    corrected = conflict.predict(image, prior)
    base = inventory.predict(image, prior)
    revised = (
        base
        if np.array_equal(prior, corrected)
        else inventory.predict(image, corrected)
    )
    masks = {"conflict": corrected, "inventory": base}
    for seed, net in networks.items():

        def trim(mask, model=net):
            return proposals(model, image, mask, methods=("trim95",))["trim95"]

        joint = trim(base)
        masks[f"joint_{seed}"] = joint
        masks[f"first_{seed}"] = (
            joint if np.array_equal(base, revised) else trim(revised)
        )
        masks[f"last_{seed}"] = (
            corrected
            if np.array_equal(prior, joint)
            else conflict.predict(image, joint)
        )
    return masks


def check(archive, roots, networks):
    with lzma.open(archive, "rb") as stream:
        product, seed, _ = json.loads(stream.readline())
    root = next(r for r in roots if r.name == product)
    inventory = PartialReview.fit(root, seed)
    conflict = ConflictReview(root, seed)
    return inspect_archive(
        archive, roots, lambda im, m, _: predict(im, m, inventory, conflict, networks)
    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:6]))
    networks = {s: train(examples(roots, s), s) for s in (42, 7)}
    for archive in map(Path, sys.argv[6:]):
        print(json.dumps(check(archive, roots, networks), allow_nan=False), flush=True)
