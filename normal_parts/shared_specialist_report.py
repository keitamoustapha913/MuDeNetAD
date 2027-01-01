"""Compare shared and role-specific limits on specialist networks."""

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
from .shared_injury import choose
from .shared_specialist import Specialist
from .shared_surplus_report import metrics, report
from .shared_surplus_report import selected as previous
from .warning_cache import score


def archive(seed, root):
    model = Specialist.learn(
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        seed,
    )
    print(seed, [(m.special, m.drops) for m in model.models], flush=True)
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
    Path(f"shared_specialist_{seed}.txt").write_bytes(
        base64.b64encode(
            gzip.compress(json.dumps([root.name, seed, rows]).encode(), mtime=0)
        )
        + b"\n"
    )


def selected(seed, method="special"):
    base = previous(seed)
    p, s, rows = json.loads(
        gzip.decompress(
            base64.b64decode(Path(f"shared_specialist_{seed}.txt").read_bytes())
        )
    )
    if s != seed or p not in base or rows.keys() != base[p].keys():
        raise ValueError("Wrong archive")
    for k, options in rows.items():
        actual, _, area = base[p][k]
        key = choose(area, options, method)
        if key is not None:
            hit, predicted = options[key]
            if not 0 <= hit <= min(actual, predicted):
                raise ValueError("Invalid counts")
            base[p][k] = [actual, hit, predicted]
    return base


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for seed in [int(sys.argv[2])] if len(sys.argv) > 2 else (42, 7):
        if len(sys.argv) > 1:
            archive(seed, Path(sys.argv[1]))
        before = previous(seed)
        for method in ("global", "fixed", "special"):
            d = selected(seed, method)
            stats = report(d)
            print(
                seed,
                method,
                metrics(stats["products"]["breakfast_box"]),
                metrics(stats["all"]),
                stats["passed"],
                flush=True,
            )
            if method == "special":
                print([(k, a) for p in d for k, a in d[p].items() if a != before[p][k]])
