"""Compare image-wide patch scoring with and without learned spatial context."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .annulus import outline
from .canopy import bank, describe, propose, summary, train
from .data import read
from .rupture_check import save


def run(root, folder):
    rows, loc = bank(read(p) for p in sorted(root.glob("train/good/*.png"))[::4])
    nets = {
        (str(seed), mode): train(rows, seed, mode == "spatial")
        for seed in (42, 7)
        for mode in ("plain", "spatial")
    }
    print(root.name, "trained", flush=True)
    records = {k: {"cal": [], "images": {}} for k in nets}
    for split in ("validation", "test"):
        for p in sorted(
            root.glob(
                "validation/good/*.png" if split == "validation" else "test/*/*.png"
            )
        ):
            im = read(p)
            a = describe(im)
            candidates = {}
            for k, net in nets.items():
                opts = propose(net, a, loc if k[1] == "spatial" else None)
                if split == "validation":
                    records[k]["cal"].append([summary(x) for x, _ in opts])
                else:
                    candidates[k] = [(summary(x), outline(im, m)) for x, m in opts]
            if split == "validation":
                continue
            g = p.parent.name
            t = (
                load_mask(root, g, p, im.shape[:2])
                if g != "good"
                else np.zeros(im.shape[:2], bool)
            )
            for k, opts in candidates.items():
                records[k]["images"][g + "/" + p.stem] = [
                    int(t.sum()),
                    [[x, int((m & t).sum()), int(m.sum())] for x, m in opts],
                ]
    for (s, mode), r in records.items():
        save(folder, root.name, s, mode, r)
    print(root.name, "done", flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for r in sys.argv[2:]:
        run(Path(r), Path(sys.argv[1]))
