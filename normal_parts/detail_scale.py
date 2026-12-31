"""Measure fine texture before and after reduction to the evaluation grid."""

import argparse
import json
import tarfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2 as cv
import numpy as np

from localization_metrics import load_mask

from .logical_scan_check import count
from .role_vacancy_check import GROUPS


def detail(image, size):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    residual = cv.absdiff(gray, cv.blur(gray, (3, 3)))
    return cv.resize(residual, size, interpolation=cv.INTER_AREA)


def source(root, archive, paths):
    if not archive.exists():
        for path in paths:
            yield path, cv.imread(str(root / path))
        return
    with tarfile.open(archive, "r|xz") as stream:
        for item in stream:
            path = Path(item.name)
            if not item.isfile() or path.parts[:1] != (root.name,):
                continue
            key = path.relative_to(root.name)
            if key in paths:
                data = stream.extractfile(item).read()
                yield key, cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)


def outlines(field, size):
    peak = np.unravel_index(field.argmax(), field.shape)
    for fraction in (0.6, 0.3):
        _, labels = cv.connectedComponents(np.uint8(field >= fraction * field[peak]))
        yield cv.resize(
            np.uint8(labels == labels[peak]), size, interpolation=cv.INTER_NEAREST
        ).astype(bool)


def calibration(features):
    def smooth(path):
        return cv.blur(features[path].astype("f"), (3, 3))

    train = np.stack([smooth(p) for p in sorted(features) if p.parts[0] == "train"])
    mean, sd = train.mean(0), train.std(0)
    scale = sd + np.median(sd) * 0.2 + 0.15

    def score(p):
        return (smooth(p) - mean) / scale

    limit = max(float(score(p).max()) for p in features if p.parts[0] != "test")
    return score, limit


def evaluate(root, features, size):
    score, limit = calibration(features)
    images = {}
    for p in sorted(features):
        if p.parts[0] != "test":
            continue
        field = score(p)
        maximum = float(field.max())
        if maximum <= limit:
            continue
        masks = list(outlines(field, size))
        group = p.parent.name
        truth = (
            np.zeros_like(masks[0])
            if group == "good"
            else load_mask(root, group, root / p, size[::-1])
        )
        images[group + "/" + p.stem] = [
            maximum,
            int(truth.sum()),
            [count(m, truth)[1:] for m in masks],
        ]
    return {"limit": limit, "images": images}


def collect(root, archives):
    cv.setNumThreads(1)
    folders = ["train/good", "validation/good", *("test/" + g for g in GROUPS)]
    paths = {p.relative_to(root) for f in folders for p in (root / f).glob("*.png")}
    native, reduced = {}, {}
    size = None
    for p, image in source(root, archives / (root.name + ".tar.xz"), paths):
        shape = tuple(round(d * 640 / max(image.shape[:2])) for d in image.shape[1::-1])
        if p in native or size not in (None, shape) or max(image.shape[:2]) <= 640:
            raise ValueError(
                f"Expected unique original images with consistent aspect ratio: {p}"
            )
        size = shape
        grid = tuple(round(d / 4) for d in size)
        native[p] = detail(image, grid)
        reduced[p] = detail(cv.resize(image, size, interpolation=cv.INTER_AREA), grid)
    if not paths or native.keys() != paths:
        raise ValueError(f"Incomplete original images for {root}")
    return {
        "reduced": evaluate(root, reduced, size),
        "native": evaluate(root, native, size),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    with ProcessPoolExecutor(3) as pool:
        records = pool.map(partial(collect, archives=args.archives), args.roots)
        print(
            json.dumps(
                {p.name: r for p, r in zip(args.roots, records)}, allow_nan=False
            )
        )
