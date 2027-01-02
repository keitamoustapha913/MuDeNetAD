"""Measure new local warnings on the saved repeated-part predictions."""

import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_dense_archive import write_masks
from .shared_dense_repaint_report import summarize
from .shared_hidden_end import frame
from .shared_mobile_sites import chroma
from .shared_palette_refine_report import load_prior, unpack
from .shared_part_patch import Patch, crops
from .shared_texture_body import train
from .shared_thick_parts import discover


def evaluate(root, out):
    normal = sorted(root.glob("train/good/*.png"))
    valid = sorted(root.glob("validation/good/*.png"))
    images = list(map(read, normal[:96]))
    xs = list(map(chroma, images))
    cut, _, k = discover(xs, [chroma(read(p)) for p in valid])
    yield f"{root.name} pair {k}"
    if k is None:
        return
    axis = frame(xs, cut, k)[:, 0]
    for seed in (42, 7):
        predict = train(images, xs, cut, k, seed)

        def aligned(im, predict=predict):
            return crops(im, chroma(im), predict, k, axis)

        groups = [aligned(im) for im in images]
        calibration = [aligned(read(p)) for p in valid + normal[96:]]
        yield from compare(root, seed, groups, calibration, aligned, out)


def stack(groups):
    return np.stack([a for group in groups for a, _ in group])


def compare(root, seed, groups, calibration, aligned, out):
    prior = load_prior(f"shared_boundary_pitch_{root.name}_{seed}.txt.xz")
    a, b = stack(groups), stack(calibration)
    patch = Patch(a, b, seed)
    prefix = f"{root.name} {seed}"
    limits = " ".join(f"{name} {value:.5f}" for name, value in patch.limits.items())
    yield f"{prefix} parts {len(a)} calibration {len(b)} {limits}"
    names = ("prior", *patch.limits, "union", "combined")
    stats = {key: [] for key in names}
    saved = []
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        key = p.relative_to(root).as_posix()
        old = unpack(prior[root.name, seed, key], im.shape[:2])
        predictions = dict.fromkeys(names, old)
        if not old.any():
            views = aligned(im)
            if views:
                predictions.update(patch.locate(old.shape, views))
        label = p.parent.name
        gt = (
            load_mask(root, label, p, old.shape)
            if label != "good"
            else np.zeros_like(old)
        )
        for name, m in predictions.items():
            stats[name].append((label, (gt & m).sum(), gt.sum(), m.sum()))
            if not old.any() and m.any():
                yield f"{prefix} {name} {key} true {gt.sum()} predicted {m.sum()} correct {(gt & m).sum()}"
        saved.append(predictions["union"])
    for name, rows in stats.items():
        for group in ("logical_anomalies", "structural_anomalies", "combined"):
            yield f"{prefix} {name} {group} {summarize(rows, group)}"
    if out:
        with lzma.open(
            out / f"shared_part_patch_{root.name}_{seed}.txt.xz", "xt"
        ) as stream:
            write_masks(root, seed, saved, stream)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    for root in map(Path, sys.argv[2:]):
        for line in evaluate(root, Path(sys.argv[1])):
            print(line, flush=True)
