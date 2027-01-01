"""Recount all five collections with hierarchical role discovery replacing binary balance."""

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
from .shared_injury_report import metrics, report
from .shared_injury_report import selected as previous
from .shared_roles import Roles
from .warning_cache import score


def measure(seed, roots):
    base = previous(seed)
    if len(roots) != len(base) or {r.name for r in roots} != base.keys():
        raise ValueError("Provide each product once")
    rows = {}
    for root in roots:
        model = Roles.learn(
            load_normals(root / "train/good"),
            load_normals(root / "validation/good"),
            seed,
            control=True,
        )
        if model is None:
            print(seed, root.name, "inactive", flush=True)
            continue
        subset = rows[root.name] = {}
        for path in sorted((root / "test").glob("*/*.png")):
            image = read(path)
            opts = dict(model.options(image))
            g = path.parent.name
            k = g + "/" + path.stem
            truth = (
                load_mask(root, g, path, image.shape[:2])
                if g != "good"
                else np.zeros(image.shape[:2], bool)
            )
            if int(truth.sum()) != base[root.name][k][0]:
                raise ValueError(k)
            subset[k] = {key: score(m, truth)[1:] for key, m in opts.items()}
        if subset.keys() != base[root.name].keys():
            raise ValueError(root.name)
        print(seed, root.name, len(subset), flush=True)
    return [seed, rows]


def archive(seed):
    return Path(f"shared_roles_{seed}.txt")


def data(seed):
    s, rows = json.loads(gzip.decompress(base64.b64decode(archive(seed).read_bytes())))
    if s != seed:
        raise ValueError("Wrong seed")
    return rows


def selected(seed, method="nested"):
    base = previous(seed)
    for p, subset in data(seed).items():
        if p not in base or subset.keys() != base[p].keys():
            raise ValueError("Invalid collection")
        for k, options in subset.items():
            actual, _, area = base[p][k]
            if not area and method in options:
                hit, predicted = options[method]
                if not 0 <= hit <= min(actual, predicted):
                    raise ValueError("Invalid counts")
                base[p][k] = [actual, hit, predicted]
    return base


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if len(sys.argv) > 1:
        action, seed = sys.argv[1], int(sys.argv[2])
        result = measure(seed, list(map(Path, sys.argv[3:])))
        if action == "verify":
            if result != [seed, data(seed)]:
                raise ValueError("Candidate counts changed")
            print("Verified", seed)
        elif action == "write":
            archive(seed).write_bytes(
                base64.b64encode(gzip.compress(json.dumps(result).encode(), mtime=0))
                + b"\n"
            )
        else:
            raise ValueError("Specify write or verify")
    else:
        from .shared_balance_report import selected as binary

        for seed in (42, 7):
            before = binary(seed)
            for method in ("single", "unchecked", "nested"):
                d = selected(seed, method)
                stats = report(d)
                print(
                    seed,
                    method,
                    metrics(stats["products"]["screw_bag"]),
                    metrics(stats["all"]),
                    stats["passed"],
                    flush=True,
                )
                print(
                    [(p, k, a) for p in d for k, a in d[p].items() if a != before[p][k]]
                )
