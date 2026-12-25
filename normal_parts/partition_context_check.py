"""Fit the partition detector from normal images and recount each binary mask."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .logical_scan_check import count
from .partition_context import PartitionContext
from .role_vacancy_check import GROUPS


def evaluate(root, seed):
    model = PartitionContext.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    return {"active": model.parts is not None, "images": recount(root, model)}


def recount(root, model):
    rows = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            mask = model.predict(image)
            truth = (
                load_mask(root, group, path, image.shape[:2])
                if group != "good"
                else np.zeros(image.shape[:2], bool)
            )
            rows[group + "/" + path.stem] = count(mask, truth)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument(
        "--verify", action="store_true", help="compare with archived replay"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    result = evaluate(args.root, args.seed)
    if args.verify:
        from .partition_context_results import baseline, verify_live

        repo = Path(__file__).resolve().parents[1]
        archive = json.loads(
            (repo / "normal_parts_partition_context_results.json").read_text()
        )
        name, seed = args.root.name, str(args.seed)
        verify_live(archive[name][seed], baseline(repo)[name][seed], result)
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))
