"""Train a disputed-pixel classifier on artificial gaps and recount real proposals."""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_fringe import examples, exercises, refine, train
from context_gap import discover, reduce_gray
from context_gap_vote import VoteReview
from context_quorum import predictions
from context_quorum_check import files
from context_split_report import data, load
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.warning_cache import score


def practice_photos(groups, threshold):
    return exercises((read(p) for p in groups[1] + groups[3]), threshold)


def worker(args):
    root, offset, seed, choices, threshold = args
    groups, _, _ = files(root)
    images = [read(p) for p in groups[offset]]
    valid = [read(p) for p in sorted((root / "validation/good").glob("*.png"))]

    stack = np.stack([reduce_gray(im) for im in images])
    model = VoteReview(
        stack, np.stack([reduce_gray(im) for im in valid]), discover(stack), seed
    )
    out = {}
    for i, (im, _) in practice_photos(groups, threshold):
        out[i] = {
            name: np.flatnonzero(m)
            for name, m in predictions(model, im, choices).items()
        }
    _, controls, test = files(root)
    for i, path in enumerate(controls + test):
        out[-1 - i] = {
            name: np.flatnonzero(m)
            for name, m in predictions(model, read(path), choices).items()
        }
    return model.limits, out


def extract(fits, i, image, threshold, pair):
    masks = []
    for j, (_, records) in enumerate(fits):
        indices = records[i].get(pair[j // 2])
        if indices is not None:
            m = np.zeros(image.shape[:2], bool)
            m.flat[indices] = True
            masks.append(m)
    return examples(image, masks, threshold)


def evaluate(root):
    records = {f: r for f, p, _, r in data() if p == root.name}
    if set(records) != {0, 2} or not all(
        r and all(r[3].values()) for r in records.values()
    ):
        return None
    threshold = np.mean([r[0] for r in records.values()])
    tasks = [
        (root, f, seed, records[f][3], threshold) for f in (0, 2) for seed in (42, 7)
    ]
    with Pool(4) as pool:
        fits = pool.map(worker, tasks)
    for j, (limits, _) in enumerate(fits):
        if limits != records[2 * (j // 2)][4][j % 2][0]:
            raise ValueError("Different calibration")
    groups, controls, test = files(root)
    reference = load("context_quorum.txt")
    output = {}
    for pair in ("13", "31"):
        rows = []
        hold = []
        for i, (im, target) in practice_photos(groups, threshold):
            e = extract(fits, i, im, threshold, pair)
            if e is not None:
                if i % 5 == 0:
                    hold.append((e, target))
                else:
                    rows.append((e[2], target[e[1]]))
        models = [train(rows, seed) for seed in (42, 7)]

        def counts(e, target, models=models):
            return [
                score(mask, target)
                for mask in [e[0], e[0] | e[1], *(refine(m, e) for m in models)]
            ]

        report = {}
        for i, path in enumerate(controls + test):
            if sum(pair[j // 2] in rec[-1 - i] for j, (_, rec) in enumerate(fits)) < 3:
                continue
            im = read(path)
            e = extract(fits, -1 - i, im, threshold, pair)
            if e is None:
                continue
            key = (
                f"audit/{i}"
                if i < len(controls)
                else path.parent.name + "/" + path.stem
            )
            target = (
                np.zeros(im.shape[:2], bool)
                if i < len(controls) or path.parent.name == "good"
                else load_mask(root, path.parent.name, path, im.shape[:2])
            )
            c = counts(e, target)
            if c[:2] != [reference[pair][k][key] for k in ("core3", "grow3")]:
                raise ValueError(key)
            report[key] = c[2:]
        if report.keys() != reference[pair]["core3"].keys():
            raise ValueError("Incomplete proposals")
        output[pair] = [
            len(rows),
            sum(len(y) for _, y in rows),
            [counts(e, t) for e, t in hold],
            report,
        ]
    return output


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(evaluate(Path(sys.argv[1])), separators=(",", ":"), allow_nan=False)
    )
