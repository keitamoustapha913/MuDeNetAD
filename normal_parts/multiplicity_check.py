"""Stress-test inventory discovery on the regular detector's normal proposals."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np
import torch

from .composition import fit
from .data import load_normals
from .inventory import Inventory
from .multiplicity import MultiplicityNet


def collect(images):
    """Observe the count inputs during an unchanged seed-42 fit."""
    rows = []
    learn = MultiplicityNet.learn

    def capture(scores, seed):
        rows.append(scores.copy())
        return learn(scores, seed)

    with patch.object(MultiplicityNet, "learn", side_effect=capture):
        detector = fit(images, 42)
    if isinstance(detector, Inventory):
        return dict(zip(("votes", "periodicity"), rows))
    return {f"radius_{i}": row for i, row in enumerate(rows)}


def gap(scores, mean):
    typical = scores.mean(0) if mean else np.median(scores, axis=0)
    return int(np.argmax(-np.diff(typical))) + 1


def compare(scores, seed, mean):
    model = MultiplicityNet.learn(scores, seed)
    result = {"original_gap": gap(scores, mean), "count": None}
    if model is not None:
        result.update(
            count=model.count,
            agreement=model.agreement,
            held_out=model.holdout,
            chance=model.chance,
            normalized_gap=gap(model.normalize(scores, model.scale), mean),
        )
    return result


def trials(scores, mean=False):
    rng = np.random.default_rng(42)
    shuffled = rng.permutation(scores.ravel()).reshape(scores.shape)
    shuffled = np.sort(shuffled, axis=1)[:, ::-1]
    result = {}
    for seed in (42, 7):
        runs = {}
        for factor in (1, 2, 4, 8, 16):
            changed = scores.copy()
            changed[:, 0] *= factor
            runs[str(factor)] = compare(changed, seed, mean)
        runs["shuffled"] = compare(shuffled, seed, mean)
        result[str(seed)] = runs
    return result


def transfer(streams, target, seed):
    """Freeze a network trained only on the other proposal sources."""
    torch.manual_seed(seed)
    model = MultiplicityNet()
    data = {}
    for key, scores in streams.items():
        scale = np.exp(np.mean(np.log(scores[scores > 0])))
        data[key] = torch.tensor(model.normalize(scores, scale), dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.025)
    for _ in range(250):
        optimizer.zero_grad()
        for key in sorted(data):
            if key == target:
                continue
            x = data[key]
            batch = x[torch.randint(len(x), (64,))]
            noisy = batch * torch.exp(torch.randn(len(batch), 1) * 0.07)
            model.objective(batch, model(noisy)).backward()
        optimizer.step()
    with torch.no_grad():
        counts = (model(data[target]) > 0).sum(1).numpy()
    hist = np.bincount(counts)
    return {"mode": int(hist.argmax()), "histogram": hist.tolist()}


def evaluate(streams):
    results = {}
    for key, scores in streams.items():
        results[key] = trials(scores, key == "votes")
        if len(streams) > 1:
            for seed in (42, 7):
                results[key][str(seed)]["transfer"] = transfer(streams, key, seed)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    streams = {}
    for root in args.roots:
        observations = collect(load_normals(root / "train/good"))
        if streams.keys() & observations.keys():
            parser.error("Use distinct proposal sources for transfer")
        streams.update(observations)
    print(json.dumps(evaluate(streams), indent=2, allow_nan=False))
