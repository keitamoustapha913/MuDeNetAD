import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_rescue import Rescue
from context_streak import Streak
from localization_metrics import load_mask
from normal_parts.data import load_normals, read
from normal_parts.warning_cache import score


def check(root, index):
    train = load_normals(root / "train/good")
    valid = load_normals(root / "validation/good")
    primary = Rescue.learn(train, valid)
    other = Streak.learn(train, valid, (13, 29))
    ref = dict(
        map(json.loads, Path("local_outline_results.txt").read_text().splitlines())
    )[root.name]["rows"]
    name, (_, old) = json.loads(Path(f"context_streak_{index}.txt").read_text())
    paths = sorted((root / "test").glob("*/*.png"))
    if root.name != name or len(ref) != len(paths):
        raise ValueError("Coverage changed")
    rows = {}
    for path in paths:
        key = path.parent.name + "/" + path.stem
        im = read(path)
        local = primary.local.predict(im)
        if not local.any() and not ref[key][2]:
            continue
        truth = (
            load_mask(root, path.parent.name, path, local.shape)
            if path.parent.name != "good"
            else np.zeros_like(local)
        )
        if score(local, truth) != ref[key]:
            raise ValueError("Local prediction changed")
        votes = []
        for i, model in enumerate((primary.edges, other)):
            options = dict(model.options(im))
            result = {}
            for kind in ("net0", "net1", "distance0", "distance1"):
                mask = options.get(kind)
                if i == 0 and (None if mask is None else score(mask, truth)) != old[
                    kind
                ].get(key):
                    raise ValueError("Edge prediction changed")
                if mask is not None:
                    result[kind] = [score(mask, truth), score(local & mask, truth)]
            votes.append(result)
        if any(votes):
            rows[key] = votes
    return name, len(paths), rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            check(Path(sys.argv[2]), int(sys.argv[1])),
            separators=(",", ":"),
            allow_nan=False,
        )
    )
