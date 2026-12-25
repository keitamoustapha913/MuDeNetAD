"""Compare distant repair evidence with the same network deprived of that evidence."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .context_repair import Repair, RepairNet, exchange, training
from .distant_prediction import calibrate
from .distant_prediction_check import collect
from .grid_context import SIZE


def fields(model, query, n, heads):
    r, impact, data = model.describe(query)
    values = {"direct": r, "total": np.sqrt(np.maximum(r * r + impact, 0))}
    for key, score in (
        ("cell", r * r),
        ("global", r * r + impact),
        ("outside", impact),
    ):
        values[key] = np.sqrt(np.maximum(score.mean(-1, keepdims=True), 0))
    results = {
        k: calibrate(torch.from_numpy(v[:n]), torch.from_numpy(v[n:]))
        for k, v in values.items()
    }
    for name, head in heads.items():
        scores = head.score(data)
        results[name] = (scores[:n].max((1, 2)).tolist(), scores[n:])
    return results


def check(root, batch, heads):
    _, train, query, n, paths, shape = batch
    good = [i for i, p in enumerate(paths) if p.parent.name == "good"]
    edited, targets = exchange(query[n:][good], 101)
    scores = fields(Repair.fit(train), np.concatenate([query, edited]), n, heads)
    y, x = np.int32(
        (np.indices((SIZE, SIZE)) + 0.5) * np.array(shape)[:, None, None] / SIZE
    )

    def record(i, truth):
        maps = {}
        for name, (peaks, grids) in scores.items():
            field = grids[i]
            full = cv.resize(field, shape[::-1])
            peak = float(field.max())
            mask = full > max(peaks)
            candidate = full > peak * 0.5
            maps[name] = [
                peak,
                int(truth[y, x].flat[field.argmax()]),
                int((mask & truth).sum()),
                int(mask.sum()),
                int((candidate & truth).sum()),
                int(candidate.sum()),
            ]
            if name.endswith(("_plain", "_repair")) or name == "direct":
                moved = np.roll(candidate, (shape[0] // 2, shape[1] // 2), axis=(0, 1))
                maps[name + "_shift"] = [int((truth & moved).sum()), int(moved.sum())]
        return [int(truth.sum()), maps]

    images = {}
    for i, path in enumerate(paths):
        group = path.parent.name
        truth = (
            load_mask(root, group, path, shape)
            if group != "good"
            else np.zeros(shape, bool)
        )
        images[group + "/" + path.stem] = record(i, truth)
    stress = {
        paths[j].stem: record(
            len(paths) + i,
            cv.resize(targets[i], shape[::-1], interpolation=cv.INTER_NEAREST) > 0,
        )
        for i, j in enumerate(good)
    }
    return {
        "validation": {k: p for k, (p, _) in scores.items()},
        "images": images,
        "stress": stress,
    }


def run(roots):
    if len(roots) < 2 or len({r.name for r in roots}) != len(roots):
        raise ValueError("Need distinct products for transfer")
    batches = [collect(root) for root in roots]
    sets = [training(b[1]) for b in batches]
    out = {}
    for i, root in enumerate(roots):
        sources = [v for j, v in enumerate(sets) if i != j]
        heads = {
            str(s) + ("_repair" if repair else "_plain"): RepairNet.fit(
                sources, s, repair=repair
            )
            for s in (42, 7)
            for repair in (False, True)
        }
        out[root.name] = check(root, batches[i], heads)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(parser.parse_args().roots), allow_nan=False, separators=(",", ":")
        )
    )
