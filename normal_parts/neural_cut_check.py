"""Refit the single-context branch and compare neural and projected material cuts."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .neural_cut import NeuralCut, proposals, transverse_cuts
from .paired_code import PairedCode
from .partial_context import PartialContext


def run(root, seed):
    record = json.loads(Path("normal_parts_context_route_results.json").read_text())[
        str(seed)
    ][root.name]
    if not record or "images" not in record or len(record["links"]) != 1:
        return None
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    detector = learn_landmarks(train, seed, refine=True)

    def locate(im):
        return np.column_stack(detector.locate(im))

    rows = {
        "radius": getattr(detector, "radius", 3),
        "train": np.stack([locate(im) for im in train]),
        "val": np.stack([locate(im) for im in val]),
    }
    code = PairedCode.learn(train, val, rows, seed)
    if sorted(code.networks) != record["links"]:
        raise ValueError("Different context fit")
    model = PartialContext.learn(code, train, val, rows, seed)
    if model is None:
        return None
    nets = (
        {
            k: NeuralCut.learn(model, train, val, rows, seed, shuffle=k == "shuffle")
            for k in ("learned", "shuffle")
        }
        if model.boundary
        else {}
    )
    result = {
        "fit": {k: [m.anchor, m.tolerance, m.accuracy] for k, m in nets.items()},
        "images": {},
    }
    if model.boundary:
        b = model.boundary
        result["original"] = [b.anchor, b.tolerance, b.radius]
    for group in ("good", "logical_anomalies", "structural_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            row = locate(im)
            masks = proposals(model, nets, im, row)
            if "band" in masks and "learned" in masks:
                cuts = transverse_cuts(model, nets["learned"], im, row)
                if cuts is not None:
                    result.setdefault("cuts", {})[group + "/" + path.stem] = (
                        cuts.tolist()
                    )
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            result["images"][group + "/" + path.stem] = [
                int(truth.sum()),
                {k: [int((m & truth).sum()), int(m.sum())] for k, m in masks.items()},
            ]
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            {r.name: run(r, args.seed) for r in args.roots},
            separators=(",", ":"),
            allow_nan=False,
        )
    )
