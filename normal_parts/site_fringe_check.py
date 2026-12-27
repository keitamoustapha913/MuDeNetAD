"""Refit the margin detector and compare per-photo counts."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise_check import recount
from .site_fringe import Margin
from .site_glyph import learn


def collect(roots):
    fitted = {}
    data = {r.name: None for r in roots}
    for r in roots:
        model = Margin.fit(
            *[load_normals(r / g / "good") for g in ("train", "validation")]
        )
        print(r.name, model and model.limit, flush=True)
        if model:
            fitted[r] = model
    examples = {r: f.examples() for r, f in fitted.items()}
    shared = (
        {str(s): learn(list(examples.values()), s) for s in (42, 7)} if examples else {}
    )
    if examples:
        plain = [f.examples(False) for f in fitted.values()]
        shared.update({"plain" + str(s): learn(plain, s) for s in (42, 7)})
    for r, f in fitted.items():
        others = [v for p, v in examples.items() if r != p]
        nets = shared.copy()
        if others:
            nets["transfer"] = learn(others, 42)
        rows = {k: {} for k in ["loose", "fixed", *nets]}
        for p in sorted(r.glob("test/*/*.png")):
            for k, mask in f.options(read(p), nets).items():
                rows[k].update(recount([p], r, [mask]))
        data[r.name] = rows
        print(r.name, {k: len(v) for k, v in rows.items()}, flush=True)
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if collect([Path(x) for x in sys.argv[1:]]) != archive("site_fringe_edge"):
        raise ValueError("Different margin counts")
