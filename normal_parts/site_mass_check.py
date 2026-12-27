"""Compare the same neural color classifier with and without area consistency."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .extent_mass_results import read as archive
from .peak_set import gradient, scan
from .site_mass import learn
from .site_set import sites


def check(root, info, chroma=False):
    images = np.stack([read(p) for p in sorted(root.glob("train/good/*.png"))])
    valid = [read(p) for p in sorted(root.glob("validation/good/*.png"))]

    def points(ims):
        return np.stack(
            [scan(gradient(im), info["radius"], info["count"])[:, 1:] for im in ims]
        )

    centers, rate, _ = sites(points(images), points(valid), info["radius"])
    if rate != info["stable"]:
        raise ValueError("Different site assignments")
    models = {
        k + str(s): learn(images, centers, s, k == "mass", chroma)
        for s in (42, 7)
        for k in ("plain", "mass")
    }
    summary = {}
    for k, m in models.items():
        obs = [m.predict(im) for im in valid]
        summary[k] = [int(sum(np.all(v[0] == 1) for v in obs)), len(valid)]
        print(
            k,
            summary[k],
            np.percentile(np.stack([v[1] for v in obs]), [0, 50, 100]),
            flush=True,
        )
    rows = {}
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        key = p.parent.name + "/" + p.stem
        truth = (
            load_mask(root, p.parent.name, p, im.shape[:2])
            if p.parent.name != "good"
            else np.zeros(im.shape[:2], bool)
        )
        rows[key] = {}
        for k, m in models.items():
            mask = m.predict(im)[-1]
            rows[key][k] = [
                int(truth.sum()),
                int((mask & truth).sum()),
                int(mask.sum()),
            ]
    return summary, rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    data = archive("site_set")
    chroma = sys.argv[1:2] == ["--chroma"]
    roots = list(map(Path, sys.argv[2:] if chroma else sys.argv[1:]))
    name = "site_chroma" if chroma else "site_mass"
    if sorted(r.name for r in roots) != sorted(data):
        raise ValueError("Supply all five products")
    out = {
        r.name: check(r, data[r.name][0], chroma)
        for r in roots
        if data[r.name][0].get("stable", 0) >= 0.95
        and data[r.name][0]["validation"] >= 0.95
    }
    with lzma.open(f"normal_parts_{name}.xz", "wt") as f:
        json.dump(out, f, allow_nan=False)
