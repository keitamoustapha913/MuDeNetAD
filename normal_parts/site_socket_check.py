"""Refit normal support models and count candidate outlines."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_socket import learn, minimum, proposal


def run(root):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    data = {}
    for s in (42, 7):
        model = learn(train, val, s)
        if model is None:
            raise ValueError("Expected paired supports")
        rows = {}
        for p in sorted(root.glob("test/*/*.png")):
            im = read(p)
            kind, m, verified = proposal(model, im)
            hit = 0
            if m is not None and m.any() and p.parent.name != "good":
                hit = int((load_mask(root, p.parent.name, p, m.shape) & m).sum())
            rows[p.parent.name + "/" + p.stem] = [
                kind,
                verified,
                hit,
                0 if m is None else int(m.sum()),
            ]
        print(root.name, s, minimum(model), model[1], flush=True)
        data[str(s)] = [minimum(model), rows]
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    routes = archive("bridge")["42"]
    if sorted(r.name for r in roots) != sorted(routes):
        raise ValueError("Supply all five products")
    data = {r.name: run(r) if routes[r.name] else None for r in roots}
    with lzma.open("normal_parts_site_socket.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
