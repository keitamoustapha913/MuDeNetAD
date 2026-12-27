"""Fit regional classifiers and count models before opening test photos."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .intruder import Intruder, proposals, same_compartment
from .portion import discover
from .repeatable import Repeatable
from .repeatable_results import read as archive


def run(root, folder, seeds=(42, 7)):
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    reference = archive(Path("normal_parts_repeatable.xz"))
    for seed in seeds:
        prior = reference[str(seed)][root.name]
        if prior is None:
            continue
        base = Repeatable.learn(train, val, seed)
        if (
            base.quality != prior["quality"]
            or [int(m.mask.sum() * 16) for m in base.groups["learned"]]
            != prior["areas"]
        ):
            raise ValueError("Different subdivision")
        model = Intruder(base, train, val, seed)
        models = discover(base, train, val, seed)
        summary = [
            [len(m.slots), m.count, m.error, int(m.region.sum())] for m in models
        ]
        print(seed, summary, flush=True)
        record = {
            "inventory": summary,
            "images": {},
            "refine": [],
            "peaks": model.peak.tolist(),
            "normal": model.typical.tolist(),
        }
        for p in sorted(root.glob("test/*/*.png")):
            im = read(p)
            opts = proposals(model, models, im)
            if opts and same_compartment(base, models, im):
                record["refine"].append(p.parent.name + "/" + p.stem)
            group = p.parent.name
            t = (
                load_mask(root, group, p, im.shape[:2])
                if group != "good"
                else im[:, :, 0] < 0
            )
            k = group + "/" + p.stem
            record["images"][k] = [
                int(t.sum()),
                {key: [int((v & t).sum()), int(v.sum())] for key, v in opts.items()},
            ]
        with lzma.open(folder / f"{seed}.xz", "wt") as f:
            json.dump({root.name: record}, f, allow_nan=False)
        print(seed, "done", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), [int(s) for s in sys.argv[3:]] or (42, 7))
