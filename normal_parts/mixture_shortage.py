"""Require both an abnormal mixture and an unusually low share."""

import numpy as np

from . import mixture_depletion as md


def shortage(shares, mean, scale):
    return ((mean - np.log(np.maximum(shares, 1e-8))) / scale).max(axis=1)


def reference(shares, n):
    train = np.log(np.maximum(shares[:n], 1e-8))
    mean = train.mean(0)
    scale = train.std(0).clip(min=1e-6)
    return mean, scale, float(shortage(shares, mean, scale).max())


def decisions(image, trained):
    labels, parts = trained
    colors = md.regions.hue_pair(md.regions.thumbnail(image))
    neural, low = set(), set()
    for j, (groups, net, limit, (mean, scale, bound)) in enumerate(parts, 1):
        shares = md.fractions(groups, colors[labels == j][None])
        if md.scores(net, shares)[0] > limit:
            neural.add(j)
        if shortage(shares, mean, scale)[0] > bound:
            low.add(j)
    return neural, low, neural & low


def inspector(root, seed):
    trained = md.learn(root, seed, reference=reference)

    def predict(image, previous):
        if previous.any() or trained is None:
            return previous
        ids = decisions(image, trained)[-1]
        return md.mask(trained[0], sorted(ids), previous.shape) if ids else previous

    return predict


def record(root, seed):
    trained = md.learn(root, seed, reference=reference)
    if trained is None:
        return None
    tests = {}
    for group in md.GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = md.read(path)
            choices = decisions(image, trained)
            if not any(choices):
                continue
            shape = image.shape[:2]
            truth = (
                np.zeros(shape, bool)
                if group == "good"
                else md.load_mask(root, group, path, shape)
            )
            tests[group + "/" + path.stem] = [
                md.count(md.mask(trained[0], sorted(ids), shape), truth)
                for ids in choices
            ]
    return tests


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    import cv2 as cv
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    roots = parser.parse_args().roots
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {s: {r.name: record(r, s) for r in roots} for s in md.SEEDS},
            separators=(",", ":"),
            allow_nan=False,
        )
    )
