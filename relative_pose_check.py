"""Compare translation scores on healthy validation photographs from five collections."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from normal_parts.data import read
from normal_parts.role_camera_check import translate
from relative_pose import choose, learn, positions, projection, responses
from shared_registration_check import metrics


def collect(root):
    paths = sorted((root / "train/good").glob("*.png"))
    selected = np.linspace(0, len(paths) - 1, 48, dtype=int)
    reference = [
        np.mean(v, 0)
        for v in zip(*(projection(read(paths[i])) for i in selected), strict=True)
    ]
    extra = [p for j, p in enumerate(paths) if j not in selected]
    rng = np.random.default_rng(42)
    pairs = []
    delta = rng.integers(-24, 25, (48, 2))
    for j, d in zip(np.linspace(0, len(extra) - 1, 48, dtype=int), delta, strict=True):
        im = read(extra[j])
        pairs.append([projection(im), projection(translate(im, d))])
    shifts = np.array([(0, 0), (12, -12), (-20, 20), (9, 17), (-15, -7)])
    test = []
    for p in sorted((root / "validation/good").glob("*.png")):
        im = read(p)
        test.append([projection(translate(im, d)) for d in shifts])
    return reference, pairs, delta, test, shifts


def check(root):
    reference, pairs, delta, test, shifts = collect(root)
    predictions = {}
    selected = []
    for axis, ref in enumerate(reference):
        for mode, radius in [("fixed", 32), ("scaled", int(len(ref) * 0.18))]:

            def scores(dataset, axis=axis, ref=ref, radius=radius):
                return np.stack(
                    [
                        [responses(v[axis], ref, radius) for v in pair]
                        for pair in dataset
                    ]
                )

            train = scores(pairs)
            held = scores(test)
            k = choose(train, delta[:, axis])
            selected.append([mode, axis, radius, k])

            def add(name, s, mode=mode):
                predictions.setdefault(mode + "_" + name, []).append(positions(s))

            add("equal", held.mean(-1))
            add("selected", held[..., k])
            add("color", held[..., 3])
            for seed in [42, 7]:
                model = learn(train, delta[:, axis], seed)
                with torch.no_grad():
                    add(str(seed), model(torch.from_numpy(held)).squeeze(-1).numpy())
    report = {}
    for k, v in predictions.items():
        a = np.stack(v, axis=-1)
        report[k] = [
            metrics(a[:, index], shifts[index]) for index in [[0, 1, 2], [0, 3, 4]]
        ]
    return {"selected": selected, "results": report}


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    for path in map(Path, sys.argv[1:]):
        print(path.name, json.dumps(check(path)), flush=True)
