"""Refit the shared predictor and compare every image with the component studies."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from .component_context import ComponentContext
from .component_replay import compare, evaluate, references
from .interior_net_results import combine, verify
from .mobile_context_results import verify as verify_mobile


def expected(root):
    def load(name):
        return json.loads((root / f"normal_parts_{name}_results.json").read_text())

    original = references(root)
    mobile = load("mobile_context")
    interiors = load("interior_net")
    verify_mobile(mobile, root)
    verify(interiors, root)
    for name, pairs in mobile.items():
        for seed, run in pairs.items():
            prior = {k: v["full"] for k, v in run["images"].items()}
            if prior.keys() != original[name][seed].keys():
                raise ValueError("Different mobile image set")
            original[name][seed] = combine(interiors[name][seed], prior)
    return original


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    actual = evaluate(args.root, args.seed, predictor=ComponentContext)
    reference = expected(Path("."))[args.root.name][str(args.seed)]
    print(json.dumps(compare(actual, reference), allow_nan=False))
