"""Reverse one end's site order after measurement to test a different relationship."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_contacts import learn, nearest, observations
from .shared_hidden_end import frame
from .shared_mobile_sites import chroma
from .shared_part_rows import pair, spacing
from .shared_texture_body import train
from .shared_thick_parts import discover, measure


def reverse(obs):
    pos, n = obs
    changed = pos.copy()
    changed[1] = n - 1 - pos[1, ::-1]
    return changed, n


def control(root):
    paths = sorted(root.glob("train/good/*.png"))[:96]
    n = len(paths)
    images = [read(p) for p in paths + sorted(root.glob("validation/good/*.png"))]
    xs = list(map(chroma, images))
    cut, _, k = discover(xs[:n], xs[n:])
    if k is None:
        return
    axis = frame(xs[:n], cut, k)[:, 0]
    for seed in (42, 7):
        predict = train(images[:n], xs[:n], cut, k, seed)
        profiles = [
            patch.mean(1)
            for im, x in zip(images[:n], xs[:n], strict=True)
            for patch, *_ in pair(predict(im), x, k, axis)
        ]
        step = spacing(profiles, k // 2)
        if step is None:
            continue
        obs = [
            observations(x, measure(im, x, cut, k), cut, step)
            for im, x in zip(images, xs, strict=True)
        ]
        examples = [reverse(o) for o in obs[:n] if o is not None]
        valid = [reverse(o) for o in obs[n:] if o is not None]
        for name, model in [
            ("same", lambda o: nearest(o)[::-1]),
            ("shuffled", learn(examples, seed, True)),
            ("trained", learn(examples, seed)),
        ]:
            hits = sum(np.array_equal(model(o), nearest(o)) for o in valid)
            print(root.name, seed, step, name, hits, len(valid), flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        control(root)
