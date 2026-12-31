"""Measure recognition of unseen edits with and without each product in training."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from . import shared_edges as shared
from .data import load_normals


@torch.no_grad()
def measure(model, pair):
    net, mu, sd = model
    clean, changed = [net((x - mu) / sd).flatten() for x in pair]
    return [
        len(clean),
        int((clean <= 0).sum()),
        int((changed > 0).sum()),
        int((changed > clean).sum()),
    ]


def audit(roots):
    masks, sets = shared.training_sets(roots)
    pooled = shared.pooled([p for group in sets.values() for p in group])
    results = {}
    for root, regions in masks.items():
        held = shared.exclude(sets, root)
        images = load_normals(root / "validation/good")
        entries = []
        for mask in regions:
            pair = shared.sample(images, mask, seed=13, amount=256)
            entries.append(
                {
                    "pixels": int(mask.sum()),
                    "runs": {
                        s: {
                            "pooled": measure(pooled[s], pair),
                            "held": measure(held[s], pair),
                        }
                        for s in pooled
                    },
                }
            )
        results[root.name] = entries
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            audit(parser.parse_args().roots), separators=(",", ":"), allow_nan=False
        )
    )
