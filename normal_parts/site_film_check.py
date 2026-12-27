"""Refit the healthy landmark detector and transparent overlays."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise_check import recount
from .site_film import Film, film_scores, proposals, views
from .site_manifold import Crowd, choose


def collect(roots):
    data = {}
    position = {}
    for root in roots:
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        models = {s: Crowd.learn(train, val, s) for s in (42, 7)}
        best, _ = choose(models, val)
        print(root.name, best, flush=True)
        data[root.name] = None
        position[root.name] = None
        if best is not None:
            review = Film.fit(models[best], train, val)
            rows = {k: {} for k in review.methods()}
            spatial = {
                k: {}
                for k in (
                    "position",
                    "position_repeat",
                    "position_open",
                    "position_repeat_open",
                    "matched",
                    "matched_open",
                )
            }
            for p in sorted(root.glob("test/*/*.png")):
                im = read(p)
                points, cubes = views(review.model, [im])
                fields = {s: film_scores(net, cubes) for s, net in review.nets.items()}
                for tag, mask in review.spatial_options(
                    fields, points[0], im.shape[:2]
                ).items():
                    spatial[tag].update(recount([p], root, [mask]))
                for tag, mask in proposals(
                    fields,
                    points[0],
                    review.model.radius,
                    im.shape[:2],
                    review.floor,
                    review.limits,
                ).items():
                    rows[tag].update(recount([p], root, [mask]))
            data[root.name] = rows
            position[root.name] = spatial
            print({k: len(v) for k, v in rows.items()}, flush=True)
    return data, position


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    if collect(map(Path, sys.argv[1:])) != (
        archive("site_film"),
        archive("site_film_position"),
    ):
        raise ValueError("Different overlay predictions")
