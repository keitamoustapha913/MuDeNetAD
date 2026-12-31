"""Test a matched healthy response threshold on partially revealed annotations."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from completion_net import examples, proposals, train
from completion_transfer import prompts
from localization_metrics import load_mask
from normal_parts.data import read


def references(root):
    paths = sorted((root / "validation/good").glob("*.png"))
    if len(paths) < 7:
        raise ValueError("Need seven healthy comparisons")
    refs = [read(paths[i]) for i in np.linspace(0, len(paths) - 1, 7, dtype=int)]
    return refs


def measure(net, root):
    refs = references(root)
    group = "structural_anomalies"
    rows = {}
    for path in sorted((root / "test" / group).glob("*.png")):
        im = read(path)
        truth = load_mask(root, group, path, im.shape[:2])
        for name, m in prompts(truth).items():
            options = proposals(net, im, m, references=refs)
            masks = [m, options["half"], options["median"], options["maximum"]]
            if any(
                (a & ~b).any()
                for a, b in [(m, masks[3]), (masks[3], masks[2]), (masks[2], masks[1])]
            ):
                raise ValueError("Invalid nested proposals")
            rows.setdefault(name, []).append(
                [
                    200
                    * np.count_nonzero(truth & a)
                    / (int(truth.sum()) + int(a.sum()))
                    for a in masks
                ]
            )
    return {k: np.asarray(v) for k, v in rows.items()}


def report(seed, product, rows, baseline):
    n, old = baseline[seed, product]
    result = {}
    for k, data in rows.items():
        avg = data.mean(0).round(5).tolist()
        if len(data) != n or avg[:2] != [old[k][0][i] for i in (0, 2)]:
            raise ValueError("Prior or visual model changed")
        delta = data[:, 1:] - data[:, :1]
        result[k] = [avg, (delta > 0).sum(0).tolist(), (delta < 0).sum(0).tolist()]
    print(json.dumps([seed, product, n, result], allow_nan=False), flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    roots = list(map(Path, sys.argv[2:]))
    net = train(examples(roots, "train", seed, 64), seed)
    data = []
    ref = {
        (s, p): (n, m)
        for s, p, n, m in map(
            json.loads, Path("completion_transfer_results.txt").read_text().splitlines()
        )
    }
    for root in roots:
        rows = measure(net, root)
        data.append(rows)
        report(seed, root.name, rows, ref)
    report(seed, "all", {k: np.concatenate([r[k] for r in data]) for k in rows}, ref)
