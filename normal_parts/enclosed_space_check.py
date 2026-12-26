"""Measure the effect of excluding learned empty regions on verified masks."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .enclosed_space import learn, spaces
from .strip_progress import comparison
from .substance_results import summarize
from .warning_cache import score, verified_masks


def run(root, cache, rows):
    inventory = json.loads(
        Path("normal_parts_shared_composition_results.json").read_text()
    )
    train = load_normals(root / "train/good")
    nets = {s: learn(train, int(s)) for s in ("42", "7", "13", "31")}
    results = {}
    for s, old in rows.items():
        guard = inventory[s]["screw_bag"]["images"]
        results[s] = {}
        for k, im, m, t in verified_masks(root, cache, s, {"images": old}):
            if not m.any() or guard[k][2]:
                continue
            for start, net in nets.items():
                for width, p, rim, mask in spaces(net, im, m):
                    results[s].setdefault(k, {}).setdefault(start, []).append(
                        [width, p, float(rim), score(mask & m, t)]
                    )
    return results


def analyze(rows, results):
    for s, old in rows.items():
        for start in ("42", "7", "13", "31"):
            for width in (0.5, 1.0, 1.5, 2.0):
                selected = old.copy()
                for k, record in results[s].items():
                    for scale, p, rim, (t, h, a) in record[start]:
                        if scale == width and p > 0.5 and rim > 0.95:
                            _, hit, pred = selected[k]
                            selected[k] = [t, hit - h, pred - a]
                print(
                    s,
                    start,
                    width,
                    round(summarize(selected)["structural_anomalies"]["dice"], 4),
                    [
                        (k, v[1] - old[k][1], v[2] - old[k][2])
                        for k, v in selected.items()
                        if old[k] != v
                    ],
                )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    rows = comparison(Path("."))[0]
    output = Path(sys.argv[3])
    if output.exists():
        with lzma.open(output, "rt") as f:
            results = json.load(f)
    else:
        results = run(Path(sys.argv[1]), Path(sys.argv[2]), rows)
        with lzma.open(output, "xt") as f:
            json.dump(results, f, allow_nan=False)
    analyze(rows, results)
