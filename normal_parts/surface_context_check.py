"""Compare integrated normal-only fits with independent surface experiments."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from .component_context_check import expected as original
from .component_replay import compare, evaluate
from .conditional_color_results import choose
from .surface_context import SurfaceContext
from .weak_texture_results import select, verify


def expected(root):
    def load(name):
        return json.loads((root / f"normal_parts_{name}_results.json").read_text())

    base = original(root)
    color = load("conditional_color")
    texture = load("weak_texture")
    verify(texture, root)
    for product, pairs in texture.items():
        for seed, run in pairs.items():
            previous = choose(color[product][seed]["images"], base[product][seed])
            base[product][seed] = select(run["images"], previous, ("wave", "copy"))
    return base


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    actual = evaluate(args.root, args.seed, predictor=SurfaceContext)
    reference = expected(Path("."))[args.root.name][str(args.seed)]
    print(json.dumps(compare(actual, reference), allow_nan=False))
