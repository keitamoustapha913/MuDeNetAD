"""Refit normal landmark and surface predictors, then audit the shared pixel combiner."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise_check import recount
from .site_film import Film, film_train, views
from .site_quorum import Combiner


def collect(roots, extra=False):
    data = {}
    for root in roots:
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        model = Film.learn(train, val)
        data[root.name] = None
        print(root.name, model is not None, flush=True)
        if model is not None:
            inspector = Combiner.fit(model, train, val)
            if extra:
                _, a = views(model.model, train)
                inspector.nets = [film_train(a, s) for s in (17, 23, 37, 53)]
            rows = {k: {} for k in inspector.methods()}
            for p in sorted(root.glob("test/*/*.png")):
                for tag, mask in inspector.options(read(p)).items():
                    rows[tag].update(recount([p], root, [mask]))
            data[root.name] = rows
            print({k: len(v) for k, v in rows.items()}, flush=True)
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    extra = sys.argv[1] == "--extra"
    if collect(map(Path, sys.argv[1 + int(extra) :]), extra) != archive(
        "site_quorum_extra" if extra else "site_quorum"
    ):
        raise ValueError("Different pixel fusion results")
