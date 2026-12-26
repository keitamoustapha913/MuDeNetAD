"""Record which prediction stages change a mask, checking each final mask against its cache."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .paired_detail import DetailInspector
from .warning_cache import pack, paths, score


def trace(model, image):
    stages = []

    def record(frame, event, value):
        if (
            event != "return"
            or frame.f_code.co_name != "predict"
            or not isinstance(value, np.ndarray)
            or value.shape != image.shape[:2]
        ):
            return
        obj = frame.f_locals.get("self")
        if obj is None or not type(obj).__module__.startswith("normal_parts."):
            return
        if not stages or not np.array_equal(stages[-1][1], value):
            stages.append((type(obj).__name__, value.copy()))

    prev = sys.getprofile()
    try:
        sys.setprofile(record)
        mask = model.predict(image)
    finally:
        sys.setprofile(prev)
    return mask, stages


def run(root, cache, seed):
    model = DetailInspector.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    data = {}
    with lzma.open(cache / f"{seed}.bin.xz", "rb") as stream:
        for path in paths(root):
            im = read(path)
            final, stages = trace(model, im)
            packed = pack(final)
            if stream.read(len(packed)) != packed:
                raise ValueError(f"Different integrated prediction on {path}")
            truth = (
                load_mask(root, path.parent.name, path, final.shape)
                if path.parent.name != "good"
                else np.zeros_like(final)
            )
            data[path.parent.name + "/" + path.stem] = [
                [name, score(m, truth)] for name, m in stages
            ]
        if stream.read(1):
            raise ValueError("Unexpected trailing predictions")
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    data = run(Path(sys.argv[2]), Path(sys.argv[3]), seed)
    with lzma.open(Path(sys.argv[4]) / f"{seed}.json.xz", "xt") as f:
        json.dump(data, f)
