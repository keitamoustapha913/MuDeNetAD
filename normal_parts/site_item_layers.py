"""Check whether multiple edge pairs support a layer on the same learned item."""

from dataclasses import dataclass

import numpy as np

from . import film
from . import site_gap_context as gaps
from . import site_item_context as context
from . import site_set_completion as sets
from .data import load_normals, read

POLICIES = ("strongest_window", "layer_peak", "layer_consensus")


@dataclass
class Items:
    cell: np.ndarray
    params: tuple
    radius: int

    def components(self, image):
        points = context.centers(image, self.cell, self.params)
        if points is None:
            return None
        rows = points.copy()
        rows[:, 2] = self.radius
        return (rows,)


def decide(poses, scores, limit, shape):
    best = scores.argmax()
    if scores[best] <= max(0, limit):
        return None, None
    mask = film.project(shape, poses[best])
    # Positive logits favor a synthetic layer over an unchanged surface.
    same = (poses[:, 5:7] == poses[best, 5:7]).all(1)
    votes = np.count_nonzero(same & (scores > 0))
    return mask, mask if votes * 2 > len(poses) else None


def inspect(root, paths, areas, seed):
    train = load_normals(root / "train/good")
    group = sets.discover(train)
    if group is None:
        return
    changes = {}
    for cell, params, _, radius in gaps.regions(train, group):
        items = Items(cell, params, radius)
        model = film.Film.learn(
            items, train[::3], load_normals(root / "validation/good"), seed
        )
        if model is None:
            continue
        for i, (path, area) in enumerate(zip(paths, areas, strict=True)):
            if area:
                continue
            image = read(path)
            found = items.components(image)
            if found is None:
                continue
            poses = film.candidates(image, found[0])
            if not len(poses):
                continue
            scores = model.score(film.features(film.patches(image, poses)))
            options = decide(poses, scores, model.limits[1], image.shape[:2])
            for j, mask in enumerate(options):
                if mask is not None:
                    changes[i, j] = changes.get((i, j), False) | mask
    for i in range(len(paths)):
        yield changes.get((i, 0)), changes.get((i, 1))
