"""Regenerate regions and retain fresh counts when the fit differs from the original."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .annulus import outline
from .canopy import bank, describe, summary, train
from .canopy_results import ARCHIVE, MODES
from .canopy_results import read as load
from .data import read
from .exemplar import reference, scan
from .rupture_check import save


def run(root, folder, seeds=("42", "7")):
    rows, loc = bank(
        (read(p) for p in sorted(root.glob("train/good/*.png"))[::4]), stable=True
    )
    nets = {
        s: [train(rows, int(s), mode == "spatial") for mode in MODES] for s in seeds
    }
    refs = {s: [reference(net, rows) for net in pair] for s, pair in nets.items()}
    old = load(ARCHIVE)
    references = dict(zip(seeds, ("42", "7"), strict=True))
    print(root.name, "trained", flush=True)
    records = {s: {m: {"cal": [], "images": {}} for m in MODES} for s in nets}
    for split in ("validation", "test"):
        for i, p in enumerate(
            sorted(
                root.glob(
                    "validation/good/*.png" if split == "validation" else "test/*/*.png"
                )
            )
        ):
            im = read(p)
            a = describe(im, stable=True)
            key = p.parent.name + "/" + p.stem
            scanned = {s: scan(pair, refs[s], a, loc) for s, pair in nets.items()}
            if split == "test":
                g = p.parent.name
                t = (
                    load_mask(root, g, p, im.shape[:2])
                    if g != "good"
                    else np.zeros(im.shape[:2], bool)
                )
            for s, results in scanned.items():
                for m, (opts, dist) in zip(MODES, results, strict=True):
                    prior = old[references[s]][m][root.name]
                    r = records[s][m]
                    if split == "validation":
                        expected = prior["cal"][i]
                        r["cal"].append(dist)
                    else:
                        total, saved = prior["images"][key]
                        if int(t.sum()) != total:
                            raise ValueError("Different annotations")
                        fresh = []
                        for x, mask in opts:
                            pred = outline(im, mask)
                            fresh.append(
                                [summary(x), int((pred & t).sum()), int(pred.sum())]
                            )
                        expected = [x for x, _, _ in saved]
                        if [item[1:] for item in saved] != [item[1:] for item in fresh]:
                            r.setdefault("recount", {})[key] = fresh
                        r["images"][key] = dist
                    if len(opts) != len(expected) or not np.allclose(
                        [summary(x) for x, _ in opts], expected, rtol=1e-4, atol=1e-4
                    ):
                        r["drift"] = r.get("drift", 0) + 1
    for s, r in records.items():
        save(folder, root.name, s, "dist", r)
    print(root.name, "done", flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    args = sys.argv[1:]
    paired = args[0] == "--partners"
    if paired:
        args.pop(0)
    for r in args[1:]:
        run(Path(r), Path(args[0]), ("13", "31") if paired else ("42", "7"))
