"""Refit moving motif space and score candidate corrections on broad predictions."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .motif_space import MotifSpace
from .motif_space_results import previous
from .patch_search import PatchSearch


def run(root, folder):
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    train = load_normals(root / "train/good")
    search = PatchSearch.learn(train)
    if search is None:
        raise ValueError("Missing prior motif search")
    m = MotifSpace(search, train)
    for seed in ("42", "7"):
        rows = previous(seed)[root.name]
        assert m.fit(train, int(seed))
        print(seed, m.count, m.lengths, m.width, flush=True)
        images = {}
        for k, (truth, _, size) in rows.items():
            if size <= m.area.sum() / 2:
                continue
            path = root / "test" / (k + ".png")
            im = read(path)
            opts = m.options(im)
            t = (
                load_mask(root, path.parent.name, path, im.shape[:2])
                if path.parent.name != "good"
                else im[:, :, 0] < 0
            )
            if int(t.sum()) != truth:
                raise ValueError("Changed annotations")
            images[k] = [
                truth,
                {key: [int((v & t).sum()), int(v.sum())] for key, v in opts.items()},
            ]
        record = {
            "images": images,
            "lengths": m.lengths.tolist(),
            "width": m.width,
            "area": int(m.area.sum()),
        }
        with lzma.open(folder / f"{seed}.xz", "wt") as f:
            json.dump({root.name: record}, f, allow_nan=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
