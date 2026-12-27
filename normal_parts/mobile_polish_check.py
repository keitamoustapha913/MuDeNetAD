"""Regenerate the original mobile warnings and evaluate outline refinement."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .mobile_copy import candidates, learn_metric, train_copy
from .mobile_fragment import options, residual
from .mobile_polish import learn, proposals
from .mobile_polish_results import previous, routes
from .mobile_residue import MobileResidue


def evaluate(model, copy, net, train, root, selected):
    metric, levels = learn_metric(model, copy, train)
    images = {}
    for k, source in selected.items():
        p = root / "test" / (k + ".png")
        im = read(p)
        if source == "net":
            prior = model.options(im)["net"]
        elif source == "copy":
            prior = candidates(model, copy, im, metric, levels)["1"][1]
        elif source == "fragment":
            mask = residual(model, im)[1]
            prior = options(model, copy, metric, levels, im, mask)["broad_pad"]
        else:
            raise ValueError("Unknown warning source")
        opts = proposals(net, im, prior)
        truth = (
            load_mask(root, p.parent.name, p, im.shape[:2])
            if p.parent.name != "good"
            else prior & False
        )
        counts = {
            key: [int((v & truth).sum()), int(v.sum())]
            for key, v in {"before": prior, **opts}.items()
        }
        images[k] = [int(truth.sum()), source, counts]
    return images


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root, folder, seed = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    selected = routes(str(seed), previous(str(seed)))[root.name]
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    model = MobileResidue.learn(train, val, seed)
    if model is None:
        raise ValueError("Missing mobile inventory")
    with torch.random.fork_rng(devices=[]):
        copy = train_copy(train, model, seed)
    net = learn(train, model.region, seed)
    data = evaluate(model, copy, net, train, root, selected)
    folder.mkdir(exist_ok=True, parents=True)
    with lzma.open(folder / f"{root.name}{seed}.xz", "wt") as f:
        json.dump(data, f, allow_nan=False)
