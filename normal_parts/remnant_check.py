"""Refit the periodic texture stage for a collection with moving motifs."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .motif_space import MotifSpace
from .patch_search import PatchSearch
from .remnant import Remnant


def run(root, folder):
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    space = MotifSpace(PatchSearch.learn(train), train)
    for seed in ("42", "7"):
        if not space.fit(train, int(seed)):
            raise ValueError("Missing mobile components")
        model = Remnant.learn(space, train, val)
        if model is None:
            raise ValueError("No recurring texture")
        rows = {}
        for p in sorted(root.glob("test/*/*.png")):
            im = read(p)
            opts = model.options(im)
            g = p.parent.name
            t = load_mask(root, g, p, im.shape[:2]) if g != "good" else im[:, :, 0] < 0
            rows[g + "/" + p.stem] = [
                int(t.sum()),
                {k: [int((v & t).sum()), int(v.sum())] for k, v in opts.items()},
            ]
        with lzma.open(folder / f"{seed}.xz", "wt") as f:
            json.dump([model.limits, rows], f)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
