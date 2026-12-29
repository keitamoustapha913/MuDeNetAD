"""Cross-fit the replacement decision between two independently learned inventories."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import site_edit_transfer as transfer
from . import site_set_edit as edits
from .data import load_normals, read
from .site_crowd import interiorvec, locate
from .site_material_codes import MaterialCodes
from .site_mobile_material import MobileMaterial
from .site_region_inventory import RegionInventory
from .site_set_edit_check import masks, summarize


def regional(model, images):
    crowd = model.mix.crowd
    points = locate(crowd.detector, images)
    codes = np.stack(
        [
            interiorvec(im, row, crowd.radius)
            for im, row in zip(images, points, strict=True)
        ]
    ).astype("f")
    return (
        points,
        (codes - model.mix.center) / model.mix.scale,
        points[:, :, 2] > crowd.limit,
    )


def prepare(root, seed, *, regional_only=False):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    model = None if regional_only else MobileMaterial.learn(train, val, seed)[0]
    if model is None:
        materials = MaterialCodes.learn(train, val, seed)
        model = (
            RegionInventory.learn(materials, train, val, seed) if materials else None
        )
        if model is None:
            return None
        observe = regional
        k = model.mix.layouts.shape[1]
    else:
        observe = edits.observations
        k = model.population.count
    paths = sorted(root.glob("test/*/*.png"))
    test = np.stack([read(p) for p in paths])
    groups = [observe(model, g) for g in (train, val, test)]
    encoded = transfer.encode(groups, k, seed)
    if isinstance(model, RegionInventory):
        base = [
            model.review(im, model.materials.options(im), p)["region_count"]
            for im, p in zip(test, groups[-1][0], strict=True)
        ]
    else:
        base = edits.library(train, groups[0], k, len(model.pattern))
    return encoded, k, (model, base, groups[-1], paths)


def evaluate(model, base, test, paths, truth, decisions, points, *, priors=None):
    records = {name: [] for name in decisions}
    for i, (path, target) in enumerate(zip(paths, truth, strict=True)):
        row, codes, active = (v[i] for v in test)
        cache = {}
        selected = {}
        for name, labels in decisions.items():
            label = labels[i]
            if label not in cache:
                if isinstance(model, RegionInventory):
                    mask = base[i]
                    if label == 3:
                        region = model.mix.crowd.part
                        x, y = row[active, :2].astype(int).T
                        if region[y, x].all():
                            mask = mask | region
                else:
                    mask = masks(model, base, row, codes, active, label, points[i])[-1]
                selected[label] = mask
                kind = path.parent.name
                cache[label] = (
                    kind == "good",
                    kind == "logical_anomalies",
                    mask.sum(),
                    target.sum(),
                    (mask & target).sum(),
                )
            records[name].append(cache[label])
            if priors is not None and name == "symmetric":
                priors.append(selected[label])
    return records


METHODS = ("count", "soft_count", "absolute", "shuffled", "relative", "symmetric")


def score(root, seed, source, target, k, context, *, repairs=None):
    decisions, points = transfer.compare(source, target, k, seed)
    shape = read(context[-1][0]).shape[:2]
    truth = [
        load_mask(root, p.parent.name, p, shape)
        if p.parent.name != "good"
        else np.zeros(shape, bool)
        for p in context[-1]
    ]
    if repairs is None:
        return evaluate(*context, truth, decisions, points)
    from . import site_material_repair as repair

    priors = []
    records = evaluate(*context, truth, decisions, points, priors=priors)
    repairs[seed] = repair.evaluate(
        context[0],
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        [read(p) for p in context[-1]],
        priors,
        seed,
        records["symmetric"],
        truth,
    )
    return records


def extend(root, previous, sources, *, repairs=None, targets=None, mixtures=None):
    result = {
        seed: dict.fromkeys(METHODS, rows["bounded"]) for seed, rows in previous.items()
    }
    for seed, choices in sources.items():
        if seed in result or len(choices) != 1:
            continue
        data = prepare(root, seed, regional_only=True)
        if data is not None:
            if mixtures is not None:
                mixtures[seed] = data[2][0].mix
            if targets is not None:
                targets[seed] = data[2][0].materials
            kwargs = {} if repairs is None else {"repairs": repairs}
            result[seed] = score(root, seed, choices[0], *data, **kwargs)
            print(
                root.name,
                seed,
                "regional transfer",
                summarize(result[seed]["symmetric"]),
                flush=True,
            )
    return result


def check(roots, seed):
    data = [prepare(root, seed) for root in roots]
    if None in data:
        raise ValueError("Both collections must have a supported inventory")
    for j, (target, k, context) in enumerate(data):
        source, n, _ = data[1 - j]
        records = score(roots[j], seed, source[0][1][:, :n], target, k, context)
        for key, rows in records.items():
            print(seed, roots[j].name, n, k, key, summarize(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=2, type=Path)
    roots = parser.parse_args().roots
    if roots[0].samefile(roots[1]):
        parser.error("Choose two distinct collections")
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for seed in (42, 7):
        check(roots, seed)
