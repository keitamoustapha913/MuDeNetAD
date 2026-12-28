"""Fit one profile network and compare with raw and held-out controls."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise_check import recount
from .site_silhouette import Silhouette, fit, infer, references, shared


def control(net, series, seed=159):
    """Estimate depth error on curved notches in healthy validation profiles."""
    rng = np.random.default_rng(seed)
    clean = []
    for x in series:
        start = rng.integers(x.shape[1] - 79, size=len(x))
        clean.extend(x[np.arange(len(x))[:, None], start[:, None] + np.arange(80)])
    clean = np.stack(clean)
    radius = rng.uniform(6, 30, (len(clean), 1))
    u = (np.arange(80) - rng.uniform(30, 50, (len(clean), 1))) / radius
    delta = np.sqrt(np.clip(1 - u * u, 0, 1)) * rng.uniform(3, 20, (len(clean), 1))
    y = clean + delta
    return [
        float(np.abs(estimate - delta).mean())
        for estimate in (y.clip(min=0), infer(net, y).clip(min=0))
    ]


def collect(roots):
    groups = references(
        (
            root,
            load_normals(root / "train/good"),
            load_normals(root / "validation/good"),
        )
        for root in roots
    )
    for root, (state, _, _) in groups.items():
        print(root.name, state[2], flush=True)
    data = {root.name: {} for root in groups}
    for seed in (42, 7):
        models = shared(groups, seed)
        for root, (state, series, val) in groups.items():
            if not series:
                data[root.name][str(seed)] = None
                continue
            model = models[root]
            net = model.net
            local = Silhouette.calibrate(state, net, series + val)
            others = [v[1] for k, v in groups.items() if k != root and v[1]]
            transfer = (
                Silhouette.calibrate(state, fit(others, seed), series + val)
                if others
                else None
            )
            print(
                root.name,
                seed,
                "depth errors",
                control(net, val),
                control(transfer.net, val) if transfer else None,
                flush=True,
            )
            record = {
                k: {}
                for k in ("raw", "network", "combined", "learned", "transfer", "local")
            }
            for path in sorted(root.glob("test/*/*.png")):
                im = read(path)
                options = model.options(im)
                options["local"] = local.options(im)["learned"]
                if transfer is not None:
                    options["transfer"] = transfer.options(im)["learned"]
                for name, mask in options.items():
                    if mask.any():
                        record[name].update(recount([path], root, [mask]))
            print(root.name, seed, model.raw_limit, model.limit, record, flush=True)
            data[root.name][str(seed)] = record
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if collect(map(Path, sys.argv[1:])) != archive("site_silhouette"):
        raise ValueError("Different profile predictions")
