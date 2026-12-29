"""Audit inferred edits on healthy, logical and damaged products."""

import argparse
from functools import partial
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import site_set_edit as edit
from .data import load_normals, read
from .peak_set import outline
from .site_correspond import compare
from .site_mass_geometry_check import summarize
from .site_mobile_material import MobileMaterial
from .site_surplus_type import stamp


def masks(model, bank, row, codes, active, label, scores):
    region = model.boundary
    if label == 0:
        empty = np.zeros_like(region)
        return empty, empty, empty
    if label != 2:
        return region, region, region
    all_parts = outline(model.population, region, row, active)
    point = np.zeros_like(region)
    shape = np.zeros_like(region)
    for j in np.flatnonzero(edit.plausible(scores, active)):
        _, u, v = row[j]
        x, y = round(u), round(v)
        cv.circle(point.view("B"), (x, y), model.population.radius * 2, 1, -1)
        stamp(shape, edit.shape(bank, codes[j]), x, y)
    return all_parts, point, shape


def evaluate(model, train, groups, paths, truth, seed):
    ref, val, test = groups
    k = model.population.count
    library = edit.library(train, ref, k, len(model.pattern))
    net = edit.fit(ref[1][:, :k], seed)
    control = edit.fit(ref[1][:, :k], seed, shuffle=True)
    label, point = edit.classify(net, val, test, k)
    learned, _ = edit.classify(net, val, test, k, direct=False)
    shuffled, random_point = edit.classify(control, val, test, k)
    _, bank, limits = model.encoders[0]
    matched = compare(bank, test[1][:, :k])[:, 1] > limits[1]
    result = {}
    for i, (path, target) in enumerate(zip(paths, truth, strict=True)):
        row, codes, active = [x[i] for x in test]

        options = partial(masks, model, library, row, codes, active)

        count = outline(model.population, model.boundary, row, active)
        prior = model.boundary if active.sum() == k and matched[i] else count
        full, points, shape = options(label[i], point[i])
        alternatives = {
            "count": count,
            "matched": prior,
            "shuffled": options(shuffled[i], random_point[i])[-1],
            "learned_count": options(learned[i], point[i])[-1],
            "all": full,
            "points": points,
            "shape": shape,
            "photo": np.full_like(shape, shape.any()),
            "rotated": shape[::-1, ::-1],
        }
        group = path.parent.name
        for key, mask in alternatives.items():
            result.setdefault(key, []).append(
                (
                    group == "good",
                    group == "logical_anomalies",
                    mask.sum(),
                    target.sum(),
                    (mask & target).sum(),
                )
            )
    for key, rows in result.items():
        print(seed, key, summarize(rows), flush=True)
    for kind in (1, 2, 3):
        part = (label == kind) & np.asarray(result["shape"])[:, 1].astype(bool)
        if part.any():
            stats = {
                key: summarize(np.asarray(result[key])[part])["mean"]
                for key in ("all", "points", "shape", "rotated", "photo")
            }
            print(seed, "predicted edit", kind, int(part.sum()), stats, flush=True)
    return result, label


def check(root, *, spans=False, trim=False, sources=None, damage=None, inventory=None):
    accepted = {}
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    paths = sorted(root.glob("test/*/*.png"))
    for seed in (42, 7):
        model, report = MobileMaterial.learn(train, val, seed)
        print(root.name, seed, report, flush=True)
        if model is None:
            continue
        test = np.stack([read(p) for p in paths])
        shape = test.shape[1:3]
        truth = [
            load_mask(root, p.parent.name, p, shape)
            if p.parent.name != "good"
            else np.zeros(shape, bool)
            for p in paths
        ]
        groups = [edit.observations(model, x) for x in (train, val, test)]
        if sources is not None:
            from .site_edit_transfer import encode

            k = model.population.count
            codes = encode(groups[:1], k, seed)[0][1][:, :k]
            sources.setdefault(seed, []).append(codes)
        accepted[seed], _ = evaluate(model, train, groups, paths, truth, seed)
        span = None
        if spans:
            from .site_span_edit_check import with_span
            from .site_span_partner import Span

            span = Span.learn(train, val, seed)
            if inventory is not None and span is not None:
                inventory[seed] = (model, span)

            extra = with_span(
                model, span, val, test, truth, accepted[seed]["shape"], seed, trim=trim
            )
            if extra is not None:
                accepted[seed].update(extra)
        if damage is not None:
            from . import site_candidate_damage as local
            from .site_set_route import breakdown

            prior = accepted[seed].get(("context", 0.25), accepted[seed]["shape"])
            damage[seed] = local.evaluate(
                model, (train, val, test), groups, prior, truth, seed, span=span
            )
            for name, rows in damage[seed].items():
                print(root.name, seed, name, breakdown(rows), flush=True)
    return accepted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser.add_argument(
        "--damage",
        action="store_true",
        help="Include length edits and local damage comparisons",
    )
    args = parser.parse_args()
    for root in args.roots:
        check(root, spans=args.damage, damage={} if args.damage else None)
