"""Compare shape alarms and outline prediction with simulated alignment changes."""

import sys
from functools import partial
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .shared_pigment_report import recount
from .shared_site_body import erase, proposals, train
from .shared_site_body_report import positions, warp
from .shared_site_completion import fit, inputs
from .shared_site_completion_report import dataset
from .shared_site_pose import pose, realign
from .shared_texture_consistency_report import add


@torch.random.fork_rng(devices=[])
@torch.no_grad()
def challenge(models, calibration):
    torch.manual_seed(123)
    bodies = [item[0] for group in calibration for item in group]
    target = inputs(bodies).reshape(len(bodies), len(bodies[0]) // 2, -1)
    observed = erase(target)
    keep = torch.arange(len(target)) % 4 != 0
    observed, target = observed[keep], target[keep]
    t = pose(observed)
    displacement = (
        (t[:, :, 2] - pose(target)[:, :, 2]).norm(dim=1) * target.shape[-1] / 2
    )
    angle = torch.atan2(t[:, 1, 0], t[:, 0, 0]).abs().rad2deg()
    x, y = realign(observed, target)
    actual = (y - x) > 0.5
    results = []
    for net, mean in models.values():
        reference = mean if net is None else net(x).sigmoid()
        pred = (reference - x).abs() > 0.5
        results.append(float(200 * (pred & actual).sum() / (pred.sum() + actual.sum())))
    return len(x), float(displacement.median()), float(angle.median()), *results


def predict(items, models, exterior, side):
    result = proposals(models["repair"], exterior, items)
    x = inputs([item[0] for item in items]).reshape(-1, side // 2, side // 2)
    for name in ("shift", "pose"):
        net, _ = models[name]
        with torch.no_grad():
            error = (x - net(x).sigmoid()).abs().numpy()
        masks = np.stack([cv.resize(e, (side, side)) > 0.5 for e in error])
        result[name] = np.square(error).sum((1, 2)), masks.astype("B")
    return result


def select(values, items, limits, shape, alarm, outline):
    if not items:
        return np.zeros(shape, bool)
    scores = values[alarm][0]
    idx = scores.argmax()
    if scores[idx] <= limits[alarm]:
        return np.zeros(shape, bool)
    return warp(values[outline][1][idx], items[idx], shape)


def evaluate(root, group=None, collect=None):
    if group is None:
        group = dataset(root)
    if group is None:
        return
    data, calibration, tests, side = group
    sites = positions(root)
    paths = sorted(root.glob("test/*/*.png"))
    for seed in (42, 7):
        exterior = fit(data, seed)
        base = train(data, seed)
        models = {
            "average": (None, base[1]),
            "repair": base,
            "shift": train(data, seed, realign=partial(realign, rotate=False)),
            "pose": train(data, seed, realign=realign),
        }
        n, *metrics = challenge(models, calibration)
        print(root.name, seed, "cuts", n, *(f"{v:.3f}" for v in metrics), flush=True)

        limits = {name: -np.inf for name in ["previous", *models]}
        for items in calibration:
            values = predict(items, models, exterior, side)
            for name, limit in limits.items():
                limits[name] = max(limit, values[name][0].max())
        rows = {}
        for path, (label, truth, items) in zip(paths, tests, strict=True):
            values = predict(items, models, exterior, side) if items else {}

            choose = partial(select, values, items, limits, truth.shape)
            site = (
                np.unpackbits(sites[seed, path], count=truth.size)
                .reshape(truth.shape)
                .astype(bool)
            )
            previous = choose("previous", "previous")
            preds = {}
            for name in models:
                for alarm in dict.fromkeys((name, "average")):
                    body = choose(alarm, name)
                    key = alarm + "_" + name
                    preds[key] = body
                    preds[key + "_add"] = site | previous | body
            if collect is not None:
                collect(seed, path, preds["average_shift_add"])
            add(rows, label, truth, preds)
        for name, group in rows.items():
            avg = np.mean(
                [
                    200 * h / (a + p)
                    for label, a, h, p in group
                    if label == "structural_anomalies"
                ]
            )
            print(root.name, seed, name, recount(group), f"{avg:.3f}", flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in sys.argv[1:]:
        evaluate(Path(root))
