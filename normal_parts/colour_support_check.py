import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .colour_support import Support, expand
from .data import load_normals, read


def run(root, folder):
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    model = Support(train, val)
    limits = model.limits
    print(root.name, model.level, limits, flush=True)
    rows = {}
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        opts = model.options(im)
        g = p.parent.name
        t = load_mask(root, g, p, im.shape[:2]) if g != "good" else im[:, :, 0] < 0
        data = {}
        for k, m in opts.items():
            if m.sum() <= limits[k]:
                continue
            data[k] = []
            for i in range(3):
                v = expand(m, i)
                data[k].append([int((v & t).sum()), int(v.sum())])
        rows[g + "/" + p.stem] = [int(t.sum()), data]
    with lzma.open(folder / f"{root.name}.xz", "wt") as f:
        json.dump([limits, rows], f)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
