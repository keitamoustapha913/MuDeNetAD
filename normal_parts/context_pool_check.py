"""Fit normal-only alarm rules and replay fixed half-height masks."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .context_pool import Quality, RankPool, examples, proposal, scores
from .context_repair import Repair, RepairNet, exchange, training
from .distant_prediction_check import collect


def check(root, batch, sets, seed):
    _, train, query, n, paths, shape = batch
    head = RepairNet.fit(sets, seed, repair=False)
    x, y = examples(train, head)
    models = [Quality.fit(x, y, seed, ordered=flag) for flag in (True, False)]
    clean = len(train) - len(train) * 2 // 3
    rank = RankPool.fit(x, y, clean)
    models.extend(
        [
            rank,
            RankPool.fit(x, y, clean, ordered=False),
            RankPool(
                rank.center,
                rank.scale,
                torch.ones_like(rank.weights) / len(rank.weights),
            ),
        ]
    )
    good = [i for i, p in enumerate(paths) if p.parent.name == "good"]
    edited, targets = exchange(query[n:][good], 101)
    fields = head.score(Repair.fit(train).describe(np.concatenate([query, edited]))[2])
    values = scores(fields, models)

    def record(i, truth):
        mask = proposal(fields[n + i], shape)
        return [
            int(truth.sum()),
            int((mask & truth).sum()),
            int(mask.sum()),
            values[n + i].tolist(),
        ]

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
        "weights": rank.weights.tolist(),
        "validation": values[:n].tolist(),
        "images": images,
        "stress": stress,
    }


def run(roots):
    if len(roots) < 2 or len({r.name for r in roots}) != len(roots):
        raise ValueError("Need distinct products")
    batches = [collect(root) for root in roots]
    sets = [training(b[1]) for b in batches]
    out = {}
    for i, root in enumerate(roots):
        sources = [v for j, v in enumerate(sets) if i != j]
        out[root.name] = {str(s): check(root, batches[i], sources, s) for s in (42, 7)}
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
