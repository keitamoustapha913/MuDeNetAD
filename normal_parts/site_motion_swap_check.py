"""Compare learned scene-part compatibility with masked reconstruction and controls."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import BIN, load_mask

from . import site_motion_swap as swap
from .data import load_normals, read
from .site_mass_geometry_check import summarize
from .site_motion_inventory import MotionInventory

METHODS = ("disabled", "shuffled", "reconstruction", "swap", "predictable")


def compare(detector, image, heads, *, review=None):
    """Reuse the original mask when the set of flagged components agrees."""
    flags = {}

    def observe(codes, original):
        flags["reconstruction"] = original
        flags["disabled"] = np.zeros_like(original)
        for key, head in heads.items():
            flags[key] = head(codes[None])[0]
        flags["predictable"] = flags["swap"] & detector.context.selected.any(1).numpy()
        return original

    def predict(check):
        scores, _ = detector.predict(image, link_check=check)
        return np.rint(scores * 255) >= BIN

    initial = predict(observe)
    if not flags:
        # A relative displacement alarm bypasses the relationship check.
        if review is not None:
            review(initial)
        return dict.fromkeys(METHODS, initial)

    def key(bits):
        return tuple(bits[1:])

    cache = {key(flags["reconstruction"]): initial}
    result = {}
    for name in METHODS:
        bits = flags[name]
        if key(bits) not in cache:
            cache[key(bits)] = predict(lambda codes, original, bits=bits: bits)
        result[name] = cache[key(bits)]
    return result


def exchanges(head, val):
    """Exchange one part at a time between all distinct validation views."""
    modes = val[:, 0].argmax(1)
    src, donor = np.where(~np.eye(len(val), dtype=bool))
    same = modes[src] == modes[donor]
    stats = []
    for j in range(1, val.shape[1]):
        edited = val[src].copy()
        edited[:, j] = val[donor, j]
        flag = head(edited)[:, j]
        stats.append(
            (
                int(flag[same].sum()),
                int(same.sum()),
                int(flag[~same].sum()),
                int((~same).sum()),
            )
        )
    return stats


def evaluate(detector, groups, root, seed, *, frame_models=None, changes=None):
    heads = {
        key: swap.fit(*groups, seed, shuffled=key == "shuffled")
        for key in ("swap", "shuffled")
    }
    for key, head in heads.items():
        print(root.name, seed, key, "exchanges", exchanges(head, groups[1]), flush=True)
    rows = {key: [] for key in METHODS}
    for i, path in enumerate(sorted(root.glob("test/*/*.png"))):
        image = read(path)
        options = {}

        def review(initial, image=image, options=options):
            from .site_frame_choice import alternatives

            options.update(alternatives(frame_models, image, initial))

        masks = compare(detector, image, heads, review=review if frame_models else None)
        group = path.parent.name
        good = group == "good"
        truth = (
            np.zeros(image.shape[:2], bool)
            if good
            else load_mask(root, group, path, image.shape[:2])
        )
        if options:
            changes[i] = (
                masks["predictable"].sum(),
                {
                    key: (mask.sum(), (mask & truth).sum())
                    for key, mask in options.items()
                },
            )
        for name, mask in masks.items():
            rows[name].append(
                (
                    good,
                    group == "logical_anomalies",
                    mask.sum(),
                    truth.sum(),
                    (mask & truth).sum(),
                )
            )
    for name, data in rows.items():
        print(root.name, seed, name, summarize(data), flush=True)
    return rows


def extend(root, previous, *, reviews=None):
    results = {
        s: dict.fromkeys(METHODS, rows["combined"]) for s, rows in previous.items()
    }
    todo = [s for s in (42, 7) if s not in results]
    if not todo:
        return results
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    for seed in todo:
        model = MotionInventory.learn(
            train,
            val,
            seed,
            foreground=True,
            motion_interior=True,
            motion_context=True,
            motion_frame=True,
        )
        if model is not None:
            d = model.detector
            groups = swap.training_codes(d, train), swap.validation_codes(d, val)
            if reviews is not None and d.relative:
                from .site_frame_choice import fit

                models = fit(d, train, seed)
                reviews[seed] = {}
                results[seed] = evaluate(
                    d, groups, root, seed, frame_models=models, changes=reviews[seed]
                )
            else:
                results[seed] = evaluate(d, groups, root, seed)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    extend(parser.parse_args().root, {})
