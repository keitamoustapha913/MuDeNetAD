"""Audit missed damage in discovered components and check the previous inspector."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_experts import groups
from .shared_filaments import Inspector
from .shared_pigment_report import recount
from .shared_surface_swap import Swap
from .shared_texture_consistency_report import add


def run(roots, seed, cache=None):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Provide five distinct roots")
    previous = {
        row[1]: " ".join(row[4:10])
        for row in (
            line.split()
            for line in Path(f"shared_filaments_{seed}.txt").read_text().splitlines()
        )
        if row[2] in ("complete", "unchanged")
    }
    if previous.keys() != {root.name for root in roots}:
        raise ValueError("Unexpected product list")
    images = [
        np.stack([read(p) for p in sorted(root.glob("train/good/*.png"))[:96]])
        for root in roots
    ]
    for j, root in enumerate(roots):
        valid = np.stack([read(p) for p in sorted(root.glob("validation/good/*.png"))])
        swap = Swap.learn(images[j], valid, seed)
        if swap is None:
            print(seed, root.name, "unchanged", previous[root.name], flush=True)
            continue
        if cache is None:
            model = Inspector.learn(
                [x for i, x in enumerate(images) if i != j], images[j], valid, seed
            )
        rows = {}
        missed = silent = covered = 0
        for path in sorted(root.glob("test/*/*.png")):
            im = read(path)
            if cache is None:
                prior = model.predict(im)
            else:
                prior = (
                    np.unpackbits(
                        cache[str(path.relative_to(root))],
                        count=im.shape[0] * im.shape[1],
                    )
                    .reshape(im.shape[:2])
                    .astype(bool)
                )
            label = path.parent.name
            truth = (
                load_mask(root, label, path, im.shape[:2])
                if label != "good"
                else np.zeros_like(prior)
            )
            outputs = swap.options(im, prior)
            add(rows, label, truth, outputs)
            if label == "structural_anomalies" and not (prior & truth).any():
                missed += 1
                if not prior.any():
                    silent += 1
                    covered += int(
                        any(
                            truth[y : y + s, x : x + s].any()
                            for _, cs in groups(im, swap.parts)
                            for x, y, s, _ in cs
                        )
                    )
        if recount(rows["prior"]) != previous[root.name]:
            raise ValueError((root.name, recount(rows["prior"]), previous[root.name]))
        print(seed, root.name, "missed", missed, silent, covered, flush=True)
        for key, row in rows.items():
            damage = [e for e in row if e[0] == "structural_anomalies"]
            avg = np.mean([200 * h / (a + p) for _, a, h, p in damage])
            wrong = sum(h == 0 and p > 0 for _, a, h, p in damage)
            print(seed, root.name, key, recount(row), f"{avg:.3f}", wrong, flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, *roots = sys.argv[1:]
    run(list(map(Path, roots)), int(seed))
