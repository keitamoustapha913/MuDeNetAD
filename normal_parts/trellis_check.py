"""Refit normal separators using three registration strategies and two scorers."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .trellis import Trellis, fit_geometry, slots


def evaluate(root, folder):
    train = load_normals(root / "train/good")
    found = slots(train)
    folder.mkdir(exist_ok=True, parents=True)
    records = {s: None for s in (42, 7)}
    if found is not None:
        val = load_normals(root / "validation/good")
        paths = sorted(root.glob("test/*/*.png"))
        for mode in ("full", "translation", "fixed"):
            geom = fit_geometry(train, *found, mode)
            x = np.stack([geom.scan(im)[0] for im in train])
            v = np.stack([geom.scan(im)[0] for im in val])
            z, mats = map(
                np.stack, zip(*(geom.scan(read(p)) for p in paths), strict=True)
            )
            for seed in (42, 7):
                if records[seed] is None:
                    records[seed] = {
                        "positions": len(found[0]),
                        "strips": len(geom.strips),
                        "active": {},
                        "images": {},
                    }
                rec = records[seed]
                for contrast in [False, True] if mode == "full" else [False]:
                    key = "contrast" if contrast else mode
                    model = Trellis.from_profiles(geom, x, v, seed, contrast)
                    rec["active"][key] = int(np.isfinite(model.limits).sum())
                    for path, mat, flags in zip(
                        paths, mats, model.flags(z), strict=True
                    ):
                        group = path.parent.name
                        name = group + "/" + path.stem
                        if not flags.any() and name in rec["images"]:
                            continue
                        t = (
                            load_mask(root, group, path, geom.template.shape)
                            if group != "good"
                            else np.zeros(geom.template.shape, bool)
                        )
                        _, opts = rec["images"].setdefault(name, [int(t.sum()), {}])
                        if flags.any():
                            mask = geom.outline(mat, model.widths, flags)
                            opts[key] = [int((mask & t).sum()), int(mask.sum())]
    for seed, record in records.items():
        with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
            json.dump(record, f, allow_nan=False)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    evaluate(Path(sys.argv[1]), Path(sys.argv[2]))
