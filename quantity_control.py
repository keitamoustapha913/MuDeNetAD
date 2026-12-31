"""Separate changes in area, location and connectivity in synthetic scenes."""

import json

import numpy as np
import torch

from adjacent_inventory import AdjacentOccupancy
from occupancy_completion import Occupancy, discrepancy
from occupancy_control import examples, exchange
from stable_appearance import StableAppearance


def variants(test):
    region = test[:, 24:28, 24:28]
    eligible = (region[..., 0] > 0.6).sum((1, 2)) >= 2
    original = test[eligible]
    joined = original.copy()
    moved = original.copy()
    deleted = original.copy()
    for i, patch in enumerate(original[:, 24:28, 24:28]):
        flat = patch.reshape(16, 3)
        red = flat[:, 0] > 0.6
        first = np.flatnonzero(red)[0]
        deleted[i, 24 + first // 4, 24 + first % 4] = flat[np.flatnonzero(~red)[0]]
        for image, order in [(joined, [5, 6, 9]), (moved, [5, 7, 13])]:
            target = np.zeros(16, bool)
            target[order[: red.sum()]] = True
            changed = np.empty_like(flat)
            changed[target] = flat[red]
            changed[~target] = flat[~red]
            image[i, 24:28, 24:28] = changed.reshape(4, 4, 3)
    return {"original": original, "moved": moved, "joined": joined, "deleted": deleted}


def evaluate(model, test):
    data = variants(test)
    reference = model.transform(data["original"])
    results = {}
    for key, images in {**data, "healthy": test, "exchange": exchange(test)}.items():
        x = model.transform(images)
        entry = {"n": len(images)}
        if key in data:
            entry["largest_feature_change"] = float(abs(x - reference).max())
        for method, pred in model.expected(x).items():
            active = discrepancy(x, pred) > model.cutoffs[method]
            entry[method] = {
                "any": int(active.any(1).sum()),
                "site": int(active[:, 54].sum()),
                "partner": int(active[:, 9].sum()),
                "other": int(np.delete(active, [9, 54], axis=1).any(1).sum()),
            }
        results[key] = entry
    return results


if __name__ == "__main__":
    torch.set_num_threads(1)
    train, valid, test = examples(300, 100), examples(90, 123), examples(90, 456)
    for seed in [42, 7]:
        for model_type in [Occupancy, AdjacentOccupancy]:
            model = model_type(train, valid, seed, encoder=StableAppearance)
            print(
                json.dumps(
                    [seed, model_type.__name__, evaluate(model, test)], allow_nan=False
                ),
                flush=True,
            )
