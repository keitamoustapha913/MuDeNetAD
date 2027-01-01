import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .shared_blend import Blend, Texture, shared_coverage
from .warning_cache import score


def run(root, seed):
    train, valid = [load_normals(root / s / "good") for s in ("train", "validation")]
    model = Blend.learn(train, valid, seed)
    if model is None:
        return root.name, seed, None
    texture = Texture(model, train, valid, seed)
    rows = {}
    for path in sorted((root / "test").glob("*/*.png")):
        image = read(path)
        proposals = model.options(image)
        proposals["base"] = model.review.predict(image)
        prior = proposals["base"]
        if "soft_net" in proposals:
            mask = proposals["soft_net"]
            share = shared_coverage(prior, model.review.masks, mask)
            for i in (1, 5, 10, 20):
                if share > i / 100:
                    proposals[f"joint{i}"] = mask
        proposals.update(texture.options(image))
        group = path.parent.name
        truth = (
            load_mask(root, group, path, image.shape[:2])
            if group != "good"
            else np.zeros(image.shape[:2], bool)
        )
        rows[group + "/" + path.stem] = [
            int(truth.sum()),
            {k: score(v, truth)[1:] for k, v in proposals.items() if v.any()},
        ]
    return root.name, seed, rows


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in sys.argv[2:]:
        print(
            json.dumps(run(Path(root), int(sys.argv[1])), separators=(",", ":")),
            flush=True,
        )
