"""Compare normal-only inventory qualification with generic regional predictions."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import site_erased_inventory as inventory
from . import site_moving_members as members
from . import site_region_prediction as regions
from .site_set_completion_check import report


def regional(images, ref, boxes, n, m, seed, labels):
    cells = regions.cell_features(images)
    z, pred = regions.territory_fit(cells[:n], cells[n:], labels, seed)
    score = np.linalg.norm(z - pred, axis=2).reshape(len(z), 32, 32)
    base = regions.alarms(score, m).repeat(4, 1).repeat(4, 2)
    centers = boxes[:, :, :2]
    crops = members.patches(images, ref, centers)
    z, pred = members.model_regions(crops, n, seed)
    tracked = members.project_move(ref, centers[n + m :], members.warnings(z - pred, m))
    tracked |= members.missing(ref, boxes, n, m)
    z, pred = members.model_regions(members.distributions(crops)[0], n, seed)
    change = np.linalg.norm(z - pred, axis=-1)
    flags = change[m:] > change[:m].max()
    colors = members.project_move(
        ref,
        centers[n + m :],
        np.broadcast_to(flags[:, :, None, None], (*flags.shape, 8, 8)),
    )
    return first(first(base, tracked), colors)


def first(a, b):
    if a.shape != b.shape:
        raise ValueError("Predictions must refer to the same grid")
    return np.where(a.any((1, 2))[:, None, None], a, b)


def routes(common, qualified):
    if qualified is None:
        return (common,) * 4
    return common, qualified, first(common, qualified), first(qualified, common)


def restore(masks, shape):
    return np.stack(
        [
            cv.resize(m.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST)
            for m in masks
        ]
    ).astype(bool)


def score(predictions, truth):
    return np.stack(
        [
            np.column_stack([p.sum((1, 2)), truth.sum((1, 2)), (truth & p).sum((1, 2))])
            for p in predictions
        ],
        1,
    )


def run(roots):
    totals = {42: [], 7: []}
    categories = []
    for root in roots:
        qualified = inventory.evaluate(root, identity=True, masks_only=True) or {}
        print(root.name, "inventory qualified", sorted(qualified), flush=True)
        train, val, test = members.gr.read_grids(root)
        ref, boxes = members.layout(train, val, test)
        labels = regions.partition(regions.proposals(train))
        paths = sorted(root.glob("test/*/*.png"))
        shape = members.gr.read(paths[0]).shape[:2]
        names = [p.parent.name for p in paths]
        categories.extend(names)
        for seed, rows in totals.items():
            raw = regional(
                np.concatenate([train, val, test]),
                ref,
                boxes,
                len(train),
                len(val),
                seed,
                labels,
            )
            predictions = routes(restore(raw, shape), qualified.get(seed))
            truth = np.stack(
                [
                    np.zeros(shape, bool)
                    if p.parent.name == "good"
                    else load_mask(root, p.parent.name, p, shape)
                    for p in paths
                ]
            )
            counts = score(predictions, truth)
            rows.append(counts)
            report(f"{root.name} {seed}", counts, names)
            del predictions, truth
        del qualified
    for seed, rows in totals.items():
        report(f"all {seed}", np.concatenate(rows), categories)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    run(parser.parse_args().roots)
