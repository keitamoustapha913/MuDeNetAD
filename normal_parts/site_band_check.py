"""Measure one-dimensional band recovery on stretched healthy validation profiles."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .site_arc_gap import collect
from .site_inventory import Inventory
from .site_radial_scale import anchored_band


def examples(samples, radii):
    rng = np.random.default_rng(19)
    lo, hi = radii
    raw = np.median(samples, axis=2).reshape(-1, samples.shape[-1])
    a = np.arange(4 * hi)
    for p in raw:
        start = rng.integers(hi, hi + 10)
        end = start + rng.integers(hi - lo, 6 * (hi - lo) + 1)
        pos = np.interp(
            a, [0, start, end, end + len(p) - 1 - hi], [0, lo, hi, len(p) - 1]
        )
        x = np.interp(pos, np.arange(len(p)), p)
        yield x, (a >= start) & (a <= end), start, start + rng.integers(-2, 3)


@torch.no_grad()
def compare(net, samples, radii, weak):
    x, truth, start, noisy = map(np.array, zip(*examples(samples, radii)))
    if weak:
        x = x * 0.3 + np.linspace(0, 35, x.shape[1])
    v = torch.tensor(x, dtype=torch.float32) / 255
    logits = net(
        ((v - v.mean(1, keepdim=True)) / (0.03 + v.std(1, keepdim=True)))[:, None]
    )[:, 0].numpy()

    def dice(mask):
        return float((2 * (mask & truth).sum(1) / (mask.sum(1) + truth.sum(1))).mean())

    results = {"independent": dice(logits > 0)}
    for name, anchors in (("exact", start), ("noisy", noisy)):
        results[name] = dice(
            np.stack([anchored_band(z, r) for z, r in zip(logits, anchors)])
        )
    return results


def check(root, seed):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    model = Inventory.learn(
        train,
        validation,
        seed,
        patterns=True,
        presence=True,
        motion=True,
        local=True,
        partial=True,
        unseen=True,
        faint_opening="anchored",
    )
    if model is None or model.faint_opening is None:
        raise ValueError("No opening model was discovered")
    detector = model.faint_opening
    _, samples = collect(validation, model.model.compact)
    for weak in (False, True):
        print(seed, weak, compare(detector.net, samples, detector.radii, weak))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    root = parser.parse_args().root
    for seed in (42, 7):
        check(root, seed)
