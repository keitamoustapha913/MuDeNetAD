"""Compare true and broken component associations on the same dense grid."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .grid_context import SIZE, describe
from .scene_balance import (
    ConditionalGrid,
    SceneBalance,
    exchange,
    exposure,
    shift,
    splits,
)
from .set_context_check import auc


def evaluate(root, seed):
    def data(folder):
        return np.stack(
            [describe(read(p)) for p in sorted((root / folder).glob("*.png"))]
        )

    train = data("train/good")
    val = data("validation/good")
    paths = [
        p
        for g in ("good", "logical_anomalies")
        for p in sorted((root / "test" / g).glob("*.png"))
    ]
    clean = sum(p.parent.name == "good" for p in paths)
    test = np.stack([describe(read(p)) for p in paths])
    h, w = read(paths[0]).shape[:2]
    y, x = np.int32(
        (np.indices((SIZE, SIZE)) + 0.5) * np.array([h, w])[:, None, None] / SIZE
    )
    truth = np.stack(
        [load_mask(root, p.parent.name, p, (h, w))[y, x] for p in paths[clean:]]
    )
    torch.manual_seed(seed + 100)
    mixed = exchange(torch.from_numpy(val), splits(len(val), SIZE))
    out = {}
    for mode in ("random", "shuffled", "intact", "augmented", "ridge"):
        model = (
            ConditionalGrid.learn(train)
            if mode == "ridge"
            else SceneBalance.learn(
                augment=mode == "augmented",
                train=train,
                seed=seed,
                shuffled=mode == "shuffled",
                steps=0 if mode == "random" else 600,
            )
        )
        scores, field = model.measure(test)
        held = model.measure(val)[0]
        broken = model.measure(mixed)[0]
        changed = exposure(torch.from_numpy(val), 6.0)
        moved = shift(torch.from_numpy(val), 0.1)
        peak = field[clean:].flatten(1).argmax(1).numpy()
        out[mode] = {
            "exchange": auc(held, broken),
            "exposure": auc(held, model.measure(changed)[0]),
            "shift": auc(held, model.measure(moved)[0]),
            "auc": auc(scores[:clean], scores[clean:]),
            "hits": int(
                truth.reshape(len(truth), -1)[np.arange(len(truth)), peak].sum()
            ),
            "clean": int((scores[:clean] > held.max()).sum()),
            "detected": int((scores[clean:] > held.max()).sum()),
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(evaluate(args.root, args.seed), allow_nan=False))
