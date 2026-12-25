"""Compare integrated normal-only fits with independent spare object experiments."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from .component_replay import compare, evaluate
from .residual_object_results import bounded, verify
from .spare_context import SpareContext
from .surface_context_check import expected as original
from .weak_texture_results import select


def expected(root):
    def load(name):
        return json.loads((root / f"normal_parts_{name}_results.json").read_text())

    base = original(root)
    scaled = load("scaled_motif")
    residual = load("residual_object")
    verify(residual, root)
    for product, pairs in residual.items():
        for seed, run in pairs.items():
            previous = select(
                scaled[product][seed]["images"], base[product][seed], ("both",)
            )
            base[product][seed] = bounded(run["images"], previous)
    return base


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    actual = evaluate(args.root, args.seed, predictor=SpareContext)
    reference = expected(Path("."))[args.root.name][str(args.seed)]
    print(json.dumps(compare(actual, reference), allow_nan=False))
