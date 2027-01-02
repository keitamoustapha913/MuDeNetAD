"""Combine healthy material expectations and recurring inventory in one evaluation."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import shared_patch_anchor as anchor
from . import shared_patch_center as center
from . import shared_patch_family as family
from . import shared_patch_material as m
from . import shared_patch_recount as recount
from . import shared_patch_relevance as relevance


def surface_fields(refs, models, condition, ids, chroma, image):
    palette, ref = refs
    colors = palette.features(image)
    fractions = ref.features(ids, condition, chroma)
    for seed, (color, mix) in models.items():
        yield seed, (color(colors), mix(fractions))


def surfaces(root, refs, models):
    ref = refs[1]
    condition = False
    if ref.groups:
        _, errors = relevance.learn(
            ref, relevance.observations(root, ref, "train/good")
        )
        condition = relevance.reference_choice(errors) == "context"
    limits = {s: np.zeros(2) for s in models}
    for _, _, *inputs in relevance.observations(root, ref, "validation/good"):
        for seed, fields in surface_fields(refs, models, condition, *inputs):
            limits[seed] = np.maximum(limits[seed], [x.max() for x in fields])
    for path, shape, *inputs in relevance.observations(root, ref, "test/*"):
        for seed, fields in surface_fields(refs, models, condition, *inputs):
            a, b = (
                m.outline(x, t, shape)
                for x, t in zip(fields, limits[seed], strict=True)
            )
            yield path, seed, a, b


def train(roots, seeds):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Expected five different collections")
    refs, colors, groups = zip(*(m.collect(root) for root in roots), strict=True)
    models = {s: (m.fit(colors, s), m.fit(groups, s)) for s in seeds}
    return refs, models


def inventory(state, row, vp, data, valid, seed):
    result = inventory_details(state, row, vp, data, valid, seed)
    return None if result is None else result[0]


def inventory_details(state, row, vp, data, valid, seed):
    scan, mass, nt, held = family.prepare(state, row, vp, data, valid)
    if scan is None or mass is None:
        return None
    k, n = row[:2]
    _, _, train, shapes, test = data
    prob = family.classify(*family.descriptors(scan), scan[0], nt, seed, True)
    total = mass + anchor.remaining(scan, state[1], nt)
    small = total < total[:held].min()
    prior = list(center.predictions(state, n, k, shapes))
    checks = recount.recheck(state, prior, train, valid, test, n, k, seed, True)
    corrected = next(masks for method, _, masks in checks if method == "agreement")
    masks = (
        mask
        for _, mask in anchor.outlines(
            scan, prob, mass, corrected, state[1], held, [small]
        )
    )
    return masks, scan, small, held


def inventories(roots, seeds):
    stored = {}

    def receive(root, state, row, vp, data, gray, seed):
        paths = sorted(root.glob("test/*/*.png"))
        values = inventory(state, row, vp, data, gray, seed)
        if values is None:
            return
        for path, mask in zip(paths, values, strict=True):
            stored[path, seed] = (mask.shape, np.packbits(mask))

    for _ in family.run(roots, seeds, on_inventory=receive):
        pass
    return stored


def unpack(entry, shape):
    original, bits = entry
    if tuple(shape) != tuple(original) or len(bits) != (np.prod(shape) + 7) // 8:
        raise ValueError("Inventory grid mismatch")
    return np.unpackbits(bits, count=int(np.prod(shape))).reshape(shape).astype(bool)


def decisions(color, material, entry):
    surface = color | material
    if entry is None:
        return {
            "surface": surface,
            "union": surface,
            "count_first": surface,
            "surface_first": surface,
            "color_first": surface,
        }
    obj = unpack(entry, color.shape)
    return {
        "surface": surface,
        "inventory": obj,
        "union": surface | obj,
        "count_first": obj if obj.any() else surface,
        "surface_first": surface if surface.any() else obj,
        "color_first": color if color.any() else (obj if obj.any() else material),
    }


def evaluate(root, stream, stored):
    records = {}
    last = None
    for path, seed, color, material in stream:
        variants = decisions(color, material, stored.get((path, seed)))
        if last != path:
            label = path.parent.name
            gt = (
                np.zeros_like(color)
                if label == "good"
                else load_mask(root, label, path, color.shape)
            )
            last = path
        for key, pred in variants.items():
            records.setdefault((seed, key), []).append((label, m.statistics(pred, gt)))
    for group in ("logical", "structural", "combined"):
        subset = {
            key: [
                stats
                for label, stats in rows
                if group == "combined" or label in ("good", group + "_anomalies")
            ]
            for key, rows in records.items()
        }
        for (seed, key), rows in subset.items():
            base = subset[seed, "surface"]
            yield f"{root.name} {key}_{seed} {group} {m.summarize(rows, base)}"


def run(roots, seeds=(42, 7)):
    refs, models = train(roots, seeds)
    stored = inventories(roots, seeds)
    for root, pair in zip(roots, refs, strict=True):
        yield from evaluate(root, surfaces(root, pair, models), stored)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in run(list(map(Path, sys.argv[1:]))):
        print(line, flush=True)
