"""Choose training duration on new synthetic exercises over healthy validation backgrounds."""

import json
import sys
from copy import deepcopy
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_zoom import batch, fit, gray_grid, prepare, proposal
from context_zoom_check import evaluate, load_normals


def choose(data, valid, seed, relight=False):
    validation = (np.stack([gray_grid(im) for im in valid]), *data[1:])
    x, y = batch(validation, np.random.default_rng(2027), 128)
    best = None
    history = {}

    @torch.no_grad()
    def observe(net, step):
        nonlocal best
        if step % 200:
            return
        masks = net(x) > 0
        value = float(2 * (y * masks).sum() / (masks.sum() + y.sum()))
        if not history or value > max(history.values()):
            best = deepcopy(net).eval()
        history[step] = value

    fit(data, seed, steps=1200, observer=observe, relight=relight)
    return best, history


def check(root, seed):
    data = prepare(load_normals(root / "train/good"))
    if data is None:
        return None
    valid = load_normals(root / "validation/good")
    model, history = choose(data, valid, seed)
    limit, changes = evaluate(root, valid, lambda image: proposal(model, image))
    return [history, limit, changes]


class ScaleReview:
    """Optionally require a spatially overlapping scale warning."""

    @classmethod
    def train(cls, images, valid, seed):
        from context_zoom_match import match, templates

        data = prepare(images)
        if data is None:
            return None
        obj = cls()
        obj.model, obj.history = choose(data, valid, seed)
        obj.limit = max(proposal(obj.model, im)[0] for im in valid)
        obj.bank = templates(data)
        obj.cutoff = max(match(obj.bank, im)[0] for im in valid)
        return obj

    def refine(self, image, prior, *, replace=False, confirm=True):
        from context_zoom_match import match

        if prior.any() and not replace:
            return prior
        v, mask = proposal(self.model, image)
        if v <= self.limit:
            return prior
        if confirm:
            strength, candidate = match(self.bank, image)
            if strength <= self.cutoff or not np.any(mask & candidate):
                return prior
        if not mask.any():
            return prior
        return mask


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            check(Path(sys.argv[1]), int(sys.argv[2])),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
