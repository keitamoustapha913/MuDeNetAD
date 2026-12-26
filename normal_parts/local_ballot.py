"""Resolve disputed pixels with synthetic damage learned from normal crops."""

import json
import lzma
import sys
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .agreement_inspector import STARTS
from .data import load_normals, read
from .discontinuity import SurfaceNet, corrupt
from .warning_cache import paths, score, unpack


def damage(crop, rng):
    if rng.random() < 0.5:
        return corrupt(crop, rng)
    # Break local continuity with a displaced piece of the same normal surface.
    _, alpha = corrupt(crop, rng)
    shifted = np.roll(crop, rng.integers(-24, 25, 2), axis=(0, 1))
    if rng.random() < 0.5:
        shifted = cv.GaussianBlur(shifted, (11, 11), 2.5)
    delta = shifted.astype("f") - crop
    visible = np.minimum(np.abs(delta).mean(2) / 24, 1)
    return np.uint8(crop + delta * alpha[:, :, None]), alpha * visible


def field(model, im):
    a = model.raw(im)
    b = model.raw(np.ascontiguousarray(im[::-1, ::-1]))[::-1, ::-1]
    return cv.resize((a + b) * 0.5, im.shape[1::-1])


def resolve(masks, raw, limits):
    bits = np.stack(masks)
    union = bits.any(0)
    active = bits[:, union].astype(float)
    common = active @ active.T
    sizes = common.diagonal()
    total = sizes[:, None] + sizes[None, :] - common
    weights = np.median(
        np.divide(common, total, out=np.ones_like(common), where=total > 0), axis=1
    )
    if not weights.any():
        weights.fill(1)
    agreement = weights @ active / weights.sum()
    base = agreement >= 0.4 - 1e-8 / weights.sum()
    support = active.sum(0)
    low, mid, high = limits
    values = raw[union]
    for name, keep in {
        "vote": base,
        "add": base | (values > high),
        "trim": base & ((support == len(masks)) | (values > low)),
        "decide": (support == len(masks)) | (values > mid),
        "adjust": (base & ((support == len(masks)) | (values > low))) | (values > high),
    }.items():
        mask = np.zeros_like(union)
        mask[union] = keep
        yield name, mask


def run(root, main, extra, second, seed):
    net = SurfaceNet.learn(load_normals(root / "train/good"), seed, damage=damage)
    validation = load_normals(root / "validation/good")
    limits = np.quantile(
        np.stack([field(net, im) for im in validation]), [0.5, 0.95, 0.999]
    )
    results = [{}, {}]
    with ExitStack() as stack:
        streams = [
            stack.enter_context(lzma.open(folder / f"{s + offset}.bin.xz", "rb"))
            for offset in (0, 1000)
            for i, s in enumerate(STARTS)
            for folder in [second if offset else main if i < 2 else extra]
        ]
        for path in paths(root):
            im = read(path)
            shape = im.shape[:2]
            masks = [
                unpack(f.read((shape[0] * shape[1] + 7) // 8), shape) for f in streams
            ]
            raw = field(net, im)
            key = path.parent.name + "/" + path.stem
            truth = (
                load_mask(root, path.parent.name, path, shape)
                if path.parent.name != "good"
                else np.zeros(shape, bool)
            )
            for i, group in enumerate(results):
                for name, mask in resolve(masks[i * 6 : i * 6 + 6], raw, limits):
                    group.setdefault(name, {})[key] = score(mask, truth)
        if any(f.read(1) for f in streams):
            raise ValueError("Unexpected trailing predictions")
    return {"limits": limits.tolist(), "groups": results}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    data = run(*map(Path, sys.argv[2:]), seed)
    with lzma.open(f"normal_parts_local_ballot_{seed}.json.xz", "xt") as f:
        json.dump(data, f, allow_nan=False)
