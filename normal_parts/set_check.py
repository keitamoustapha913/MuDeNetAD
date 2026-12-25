"""Measure unordered completion on normal deletions and real logical images."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .set_completion import SetCompletion, hide_one, unmatched
from .set_presence import learn


def errors(net, points, mean, seed):
    visible, target = hide_one(points)
    predicted = net.predict(visible)
    shuffled = np.random.default_rng(seed).permutation(predicted)

    def rmse(x):
        return float(np.mean(np.sum((target - x) ** 2, -1)) ** 0.5)

    return {
        "deletions": len(target),
        "mean": rmse(mean),
        "matching": rmse(unmatched(visible, net.centers.numpy())),
        "network": rmse(predicted),
        "shuffled": rmse(shuffled),
    }


def evaluate(root, rows, seed):
    train = rows["train"][:, :-1, :2]
    net = SetCompletion.fit(train, seed)
    mean = train.mean((0, 1))
    validation = errors(net, rows["cal"][:, :-1, :2], mean, seed)
    usable = validation["network"] < validation["mean"]
    lower = np.quantile(rows["train"][:, -2, 2], 0.1)
    upper = np.quantile(rows["train"][:, -1, 2], 0.9)
    result = {
        "validation": validation,
        "normal_test": errors(net, rows["good"][:, :-1, :2], mean, seed),
        "usable": bool(usable and lower > upper),
    }
    if lower <= upper:
        return result

    def missing(group):
        return np.flatnonzero(
            (rows[group][:, :, 2] >= (lower + upper) / 2).sum(1) == train.shape[1] - 1
        )

    indices = missing("logical")
    result.update(
        normal_alarms=len(missing("good")),
        normal_images=len(rows["good"]),
        logical_candidates=len(indices),
        logical_images=len(rows["logical"]),
    )
    if result["usable"]:
        check = learn(load_normals(root / "train/good"), train, seed)
        if check is not None:
            # Remove the weakest of the expected peaks on each validation image.
            def evidence(image, row):
                visible = row[None, :-2, :2]
                return float(check(image, net.predict(visible), visible[0])[0])

            limit = min(
                evidence(im, row)
                for im, row in zip(
                    load_normals(root / "validation/good"), rows["cal"], strict=True
                )
            )
            if np.isfinite(limit):
                result["presence_limit"] = limit
                for group, folder in [
                    ("good", "good"),
                    ("logical", "logical_anomalies"),
                ]:
                    files = sorted((root / "test" / folder).glob("*.png"))
                    result["verified_" + group] = [
                        files[i].stem
                        for i in missing(group)
                        if evidence(read(files[i]), rows[group][i]) < limit
                    ]
    if not len(indices):
        return result
    visible = rows["logical"][indices, :-2, :2]
    paths = sorted((root / "test/logical_anomalies").glob("*.png"))
    if len(paths) != len(rows["logical"]):
        raise ValueError("Logical image count disagrees with landmark rows")
    predictions = {
        "matching": unmatched(visible, net.centers.numpy()),
        "network": net.predict(visible),
    }
    hits = {key: [] for key in predictions}
    for j, i in enumerate(indices):
        path = paths[i]
        mask = load_mask(root, path.parent.name, path, read(path).shape[:2])
        for method, points in predictions.items():
            x, y = np.rint(points[j]).astype(int)
            if 0 <= y < len(mask) and 0 <= x < mask.shape[1] and mask[y, x]:
                hits[method].append(path.stem)
    return {**result, "hits": hits}


def run(root, seed):
    train = load_normals(root / "train/good")
    model = learn_landmarks(train, seed, refine=True)
    if model is None:
        return {"status": "no_landmarks"}

    def observations(images):
        return np.stack([np.column_stack(model.locate(image)) for image in images])

    return evaluate(
        root,
        {
            "train": observations(train),
            "cal": observations(load_normals(root / "validation/good")),
            "good": observations(load_normals(root / "test/good")),
            "logical": observations(load_normals(root / "test/logical_anomalies")),
        },
        seed,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    print(json.dumps(run(args.root, args.seed)))
