"""Evaluate learned material shift and absence reviews on the same live masks."""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from absence_neighbors import NeighborReview
from localization_metrics import load_mask
from material_evidence import LearnedReview
from normal_parts import live_layout, live_resume
from normal_parts.data import load_normals, read
from normal_parts.live_evaluate import report
from normal_parts.logical_scan_check import count
from normal_parts.mark_frame import rotate


@dataclass
class MaterialInspector:
    scene: object
    shift: object
    absence: object

    @classmethod
    def fit(cls, scene, root, seed):
        if scene.lighting is not None:
            raise ValueError("This comparison requires the default unadjusted lighting")
        train = load_normals(root / "train/good")
        valid = load_normals(root / "validation/good")
        return cls(
            scene,
            LearnedReview.fit(train, valid, seed),
            NeighborReview.fit(train, valid, seed),
        )

    def paired(self, image):
        baseline = self.scene.predict(image)
        if not baseline.any():
            return baseline, baseline, baseline, baseline
        if self.scene.orientation is None:
            aligned, turns = image, 0
        else:
            aligned, turns = self.scene.orientation.align(image)
        prior = rotate(baseline, turns)
        shifted = prior if self.shift is None else self.shift.predict(aligned, prior)
        extended = self.absence.predict(aligned, prior)
        return (
            baseline,
            rotate(shifted, -turns),
            rotate(extended, -turns),
            rotate(shifted | extended, -turns),
        )

    def predict(self, image):
        return self.paired(image)[-1]


def measure(root, model, keys):
    records = {}
    for key in keys:
        group, stem = key.split("/")
        image = read(root / "test" / group / (stem + ".png"))
        masks = model.paired(image)
        truth = (
            np.zeros_like(masks[0])
            if group == "good"
            else load_mask(
                root, group, root / "test" / group / (stem + ".png"), masks[0].shape
            )
        )
        first = count(masks[0], truth)
        records[key] = [first] + [
            first if np.array_equal(mask, masks[0]) else count(mask, truth)
            for mask in masks[1:]
        ]
        if records[key][-1] != first:
            print(root.name, key, records[key], file=sys.stderr, flush=True)
    return records


def identity(roots, seed):
    base = Path(__file__).resolve().parent
    files = [
        base / name
        for name in (
            "material_pair.py",
            "absence_neighbors.py",
            "material_absence.py",
            "material_evidence.py",
            "material_boundary_review.py",
        )
    ]
    state = live_resume.manifest(roots, seed)
    state["reviews"] = live_resume.digest(files, base)
    return json.dumps(state, sort_keys=True).encode(), state["products"]


def run(roots, seed, directory):
    roots = [root.resolve() for root in roots]
    if len(roots) < 2 or len({root.name for root in roots}) != len(roots):
        raise ValueError("Need distinct collections for transfer")
    directory.mkdir(parents=True, exist_ok=True)
    signature, products = identity(roots, seed)
    header = directory / "manifest.json"
    if header.exists():
        if header.read_bytes() != signature:
            raise ValueError("Paired evaluation inputs changed")
    else:
        if any(directory.iterdir()):
            raise ValueError("Expected an empty checkpoint directory")
        live_resume.save(header, signature)
    records = {}
    prepared = []
    for i, root in enumerate(roots):
        path = directory / f"paired-{i}.json"
        if path.exists():
            checksum, data = path.read_bytes().split(b"\n", 1)
            if checksum != live_resume.checksum(path, signature, data):
                raise ValueError("Damaged paired checkpoint")
            payload = json.loads(data)
            rows = payload["rows"]
            if list(rows) != products[i]["keys"] or any(
                len(row) != 4 for row in rows.values()
            ):
                raise ValueError("Incomplete paired checkpoint")
            records[root.name] = rows
            train = np.asarray(payload["training"], dtype=payload["dtype"])
            prepared.append((None, {"train": train}))
        else:
            print("Preparing", root.name, file=sys.stderr, flush=True)
            prepared.append(live_layout.prepare(root, seed))
    for i, root in enumerate(roots):
        if root.name in records:
            continue
        print("Fitting", root.name, file=sys.stderr, flush=True)
        scene = live_resume.fit_one(roots, prepared, seed, i)
        model = MaterialInspector.fit(scene, root, seed)
        print("Inspecting", root.name, file=sys.stderr, flush=True)
        rows = measure(root, model, products[i]["keys"])
        del scene, model
        records[root.name] = rows
        train = prepared[i][1]["train"]
        path = directory / f"paired-{i}.json"
        data = json.dumps(
            {"rows": rows, "training": train.tolist(), "dtype": train.dtype.str},
            allow_nan=False,
        ).encode()
        live_resume.save(
            path, live_resume.checksum(path, signature, data) + b"\n" + data
        )
        print("Saved", root.name, len(rows), file=sys.stderr, flush=True)
    if signature != identity(roots, seed)[0]:
        raise ValueError("Inputs changed during evaluation")
    return {
        name: report(
            {p: {k: v[i] for k, v in rows.items()} for p, rows in records.items()}
        )
        for i, name in enumerate(("baseline", "shift", "absence", "combined"))
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(run(args.roots, args.seed, args.checkpoint), allow_nan=False))
