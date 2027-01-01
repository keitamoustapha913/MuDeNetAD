"""Measure over-warning when a texture deficit overrides local predictions."""

import base64
import gzip
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .shared_amount import TextureAmount
from .shared_mate_report import metrics, report
from .shared_mate_report import selected as previous
from .warning_cache import score


def archive(seed, root):
    model = TextureAmount.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    print(seed, model.examples, model.span, model.limit, flush=True)
    rows = {}
    for path in sorted((root / "test").glob("*/*.png")):
        image = read(path)
        opts = dict(model.options(image))
        g = path.parent.name
        truth = (
            load_mask(root, g, path, image.shape[:2])
            if g != "good"
            else np.zeros(image.shape[:2], bool)
        )
        rows[g + "/" + path.stem] = {
            key: score(m, truth)[1:] for key, m in opts.items()
        }
    Path(f"shared_amount_{seed}.txt").write_bytes(
        base64.b64encode(
            gzip.compress(json.dumps([root.name, seed, rows]).encode(), mtime=0)
        )
        + b"\n"
    )


def selected(seed, overwrite=False):
    base = previous(seed)
    p, s, rows = json.loads(
        gzip.decompress(
            base64.b64decode(Path(f"shared_amount_{seed}.txt").read_bytes())
        )
    )
    if s != seed or p not in base or rows.keys() != base[p].keys():
        raise ValueError("Wrong archive")
    for k, options in rows.items():
        actual, _, area = base[p][k]
        if "low" in options:
            hit, predicted = options["low"]
            if not 0 <= hit <= min(actual, predicted):
                raise ValueError("Invalid counts")
            if overwrite or not area:
                base[p][k] = [actual, hit, predicted]
    return base


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for seed in (42, 7):
        if len(sys.argv) > 1:
            archive(seed, Path(sys.argv[1]))
        before = previous(seed)
        for overwrite in (True, False):
            d = selected(seed, overwrite)
            stats = report(d)
            print(
                seed,
                overwrite,
                metrics(stats["products"]["screw_bag"]),
                metrics(stats["all"]),
                stats["passed"],
                flush=True,
            )
            if not overwrite:
                print(
                    [(p, k, a) for p in d for k, a in d[p].items() if a != before[p][k]]
                )
