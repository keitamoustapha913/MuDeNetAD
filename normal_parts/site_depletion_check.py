"""Compare equal and fitted weights on simulated omissions from healthy validation photos."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .site_depletion import Depletion, patches
from .site_material_codes import MaterialCodes
from .site_region_inventory import clean_parts


def compare(parts, train, validation, seed):
    models = [
        Depletion.learn(parts, train, validation, seed, mode)
        for mode in ("learned", "direct")
    ]
    if any(model is None for model in models):
        raise ValueError("No usable material regions")
    fields = np.stack([patches(im, parts[0][0].shape) for im in validation])
    totals = {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1001)
        for j, (mask, _) in enumerate(parts):
            pool = torch.from_numpy(fields[:, mask]).repeat_interleave(10, dim=0)
            delta = pool - pool.mean(1, keepdim=True)
            direction = torch.randn(len(pool), 1, pool.size(2))
            rank = (
                (delta / delta.std(1, keepdim=True).clamp_min(0.01)) * direction
            ).sum(2)
            for fraction in (0.1, 0.2, 0.333):
                size = round(pool.size(1) * (1 - fraction))
                kept = pool[
                    torch.arange(len(pool))[:, None], rank.topk(size).indices
                ].numpy()
                hits = []
                for model in models:
                    rule = model.mixtures[j]
                    hits.append(sum(rule.score(row) > rule.limit for row in kept))
                totals.setdefault(fraction, np.zeros(3, dtype=int))
                totals[fraction] += [*hits, len(pool)]
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    train = load_normals(args.root / "train/good")
    validation = load_normals(args.root / "validation/good")
    print("seed fraction learned direct total")
    for seed in (42, 7):
        model = MaterialCodes.learn(train, validation, seed)
        if model is None:
            raise ValueError("No material codes")
        parts = clean_parts(model.parts)
        for fraction, counts in compare(parts, train, validation, seed).items():
            print(seed, fraction, *counts, flush=True)
