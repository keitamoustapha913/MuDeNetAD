import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from context_identity import candidate, confidence, samples, train
from context_novel import Novel
from moving_modes_report import load
from normal_parts.data import load_normals, read


def check(root, span=3, seeds=(42, 7)):
    images = load_normals(root / "train/good")
    model = Novel.learn(images)
    if model is None:
        return None
    data = samples(model, images, span)
    nets = [train(data, s) for s in seeds]
    result = {}
    limit, rows = load("context_edge_results.txt")
    for k, (score, counts) in rows.items():
        im = read(root / "test" / (k + ".png"))
        v, mask, _ = model.locate(im)
        if v != score or mask.sum() != counts[2] or v <= limit:
            raise ValueError(k)
        tile = candidate(im, mask, model.search.outer * 1.5 * span)
        result[k] = [confidence(n, tile) for n in nets]
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            check(
                Path(sys.argv[1]),
                float(sys.argv[2]) if len(sys.argv) > 2 else 3,
                (13, 31) if "--extra" in sys.argv else (42, 7),
            ),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
