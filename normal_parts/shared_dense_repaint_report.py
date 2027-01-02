"""Test color transfer and review frozen predictions at full evaluation resolution."""

import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_dense_archive import write_masks
from .shared_dense_repaint import calibrate, examples, fit, options
from .shared_palette_refine_report import load_prior, unpack
from .shared_pigment import palette


def collect(root):
    images = list(map(read, sorted(root.glob("train/good/*.png"))[:96]))
    ref = palette(images)
    limits = calibrate(ref, map(read, sorted(root.glob("validation/good/*.png"))))
    return examples(images), ref, limits


def summarize(rows, group):
    use = np.array(
        [label in (group, "good") or group == "combined" for label, *_ in rows]
    )
    healthy = np.array([label == "good" for label, *_ in rows])[use]
    hit, actual, pred = np.array([r[1:] for r in rows])[use].T
    mean = np.mean(200 * hit[~healthy] / (actual + pred)[~healthy].clip(min=1))
    pooled = 200 * hit.sum() / max(1, (actual + pred).sum())
    return f"hits {np.count_nonzero(hit)} alarms {np.count_nonzero(pred[healthy])} mean {mean:.3f} pooled {pooled:.3f}"


def unguarded(old, new):
    if not new.any():
        return old
    if not old.any() or (old & new).sum() >= new.sum() / 2:
        return new
    return old | new


def review(old, new, expand=False):
    if not new.any() or 4 * new.sum() < old.sum():
        return old
    if expand:
        new = (
            cv.dilate(
                new.astype("B"), cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
            )
            > 0
        )
    return unguarded(old, new)


def evaluate(roots, sets, source=None, save_to=None):
    rows = [a[0] for a in sets]
    seeds = (42, 7)
    shared = {s: fit(np.concatenate(rows), s) for s in seeds}
    for i, (root, (_, ref, limits)) in enumerate(zip(roots, sets, strict=True)):
        nets = {f"shared{s}": shared[s] for s in seeds}
        for seed in seeds:
            nets[f"excluded{seed}"] = fit(
                np.concatenate(rows[:i] + rows[i + 1 :]), seed
            )
        yield f"{root.name} limits {limits[0]:.5f} {limits[1]:.5f}"
        priors = (
            {}
            if source is None
            else {s: load_prior(path) for s, path in source.get(root.name, {}).items()}
        )
        results = {}
        saved = {s: [] for s in priors}
        for p in sorted(root.glob("test/*/*.png")):
            im = read(p)
            masks = options(ref, limits, im, nets)
            for s, archive in priors.items():
                shape = im.shape[:2]
                packed = archive[root.name, s, p.relative_to(root).as_posix()]
                if len(packed) == (np.prod(shape) + 7) // 8:
                    old = unpack(packed, shape)
                else:
                    old = (
                        unpack(packed, tuple(v // 2 for v in shape))
                        .repeat(2, axis=0)
                        .repeat(2, axis=1)
                    )
                masks[f"prior{s}"] = old
                new = masks[f"shared{s}_strict"]
                masks[f"direct_review{s}"] = review(old, masks["direct"])
                masks[f"union{s}"] = old | new
                masks[f"unguarded{s}"] = unguarded(old, new)
                masks[f"guarded{s}"] = review(old, new)
                masks[f"expanded_direct{s}"] = review(old, masks["direct"], True)
                masks[f"transfer{s}"] = review(old, masks[f"excluded{s}_strict"], True)
                masks[f"review{s}"] = review(old, new, True)
                saved[s].append(masks[f"review{s}"])
                if not np.array_equal(old, saved[s][-1]):
                    yield f"{root.name} {s} changed {p.relative_to(root)} old {old.sum()} new {saved[s][-1].sum()}"
            label = p.parent.name
            truth = (
                np.zeros(im.shape[:2], bool)
                if label == "good"
                else load_mask(root, label, p, im.shape[:2])
            )
            actual = int(truth.sum())
            for key, mask in masks.items():
                results.setdefault(key, []).append(
                    (label, int((mask & truth).sum()), actual, int(mask.sum()))
                )
        for key, values in results.items():
            for kind in ("logical_anomalies", "structural_anomalies", "combined"):
                yield f"{root.name} {key} {kind} {summarize(values, kind)}"
        if save_to is not None:
            for seed, out in saved.items():
                with lzma.open(
                    save_to / f"shared_dense_repaint_{root.name}_{seed}.txt.xz", "xt"
                ) as stream:
                    write_masks(root, seed, out, stream)


def inputs(roots):
    return {
        r.name: {
            s: path
            for s in (42, 7)
            for path in [Path(f"shared_dense_compartment_{r.name}_{s}.txt.xz")]
            if path.exists()
        }
        for r in roots
    }


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[2:]))
    if len(roots) < 2 or len({r.resolve() for r in roots}) != len(roots):
        raise ValueError("Supply distinct product collections")
    for line in evaluate(
        roots, list(map(collect, roots)), inputs(roots), Path(sys.argv[1])
    ):
        print(line, flush=True)
