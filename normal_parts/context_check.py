"""Stress-test masked prediction with unrelated measurements on real normal codes."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np
import torch

from .composition import fit
from .context import ContextNet
from .data import load_normals


def collect(normal, seed):
    """Record the normal examples used by the final appearance or length predictor."""
    observed = {}
    original = ContextNet.fit

    def capture(codes, seed, *, groups=None):
        net = original(codes, seed, groups=groups)
        observed[net] = (codes, groups)
        return net

    with patch.object(ContextNet, "fit", side_effect=capture):
        detector = fit(normal, seed)
    model = getattr(detector, "extent", detector)
    return observed.get(getattr(model, "context", None))


@torch.no_grad()
def previous(model, train, test):
    """Original whole-slot gate, with the exact same fitted weights."""

    def errors(values):
        x = torch.tensor(values, dtype=torch.float32)
        return (x - model(x)).square().mean(-1).sqrt()

    limit = errors(train).amax(0) + 0.05
    return ((errors(test) > limit) & (model.gain > 0.5)).numpy()


def compare(codes, groups, seed, extra):
    """Hold out entire source images, then switch the last component's identity."""
    rng = np.random.default_rng(1284)
    if groups is None:
        groups = np.arange(len(codes))
    ids = rng.permutation(np.unique(groups))
    held = ids[: len(ids) // 4]
    train = ~np.isin(groups, held)
    rows = np.array([rng.choice(np.flatnonzero(groups == g)) for g in held])
    test = codes[rows]
    types = test[:, -1].argmax(1)
    if len(np.unique(types)) < 2:
        raise ValueError("Intervention needs at least two observed variants")
    donors = [rng.choice(np.flatnonzero(types != t)) for t in types]
    nuisance = rng.random((*codes.shape[:2], extra))
    features = np.concatenate([codes, nuisance], axis=-1)
    x = features[train]
    net = ContextNet.fit(x, seed, groups=groups[train])
    clean = features[rows]
    conflict = clean.copy()
    conflict[:, -1] = clean[donors, -1]
    stacked = np.concatenate([clean, conflict])
    result = {
        "train_sources": int(len(ids) - len(held)),
        "holdout_sources": len(held),
        "selected_original": net.selected[:, : codes.shape[-1]].sum(1).tolist(),
        "selected_extra": int(net.selected[:, codes.shape[-1] :].sum()),
    }
    for key, alarms in (
        ("whole_slot", previous(net, x, stacked)),
        ("held_out_features", net.deviations(stacked) > 1),
    ):
        intact, swapped = np.split(alarms, 2)
        result[key] = {
            "clean_alarms": int(intact.any(1).sum()),
            "conflicts": int(swapped.any(1).sum()),
            "changed_slot": int(swapped[:, -1].sum()),
        }
    return result


def trials(codes, groups):
    return {
        str(seed): {
            str(extra): compare(codes, groups, seed, extra) for extra in (0, 12)
        }
        for seed in (42, 7)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    sample = collect(load_normals(args.root / "train/good"), 42)
    if sample is None:
        parser.error("No masked appearance or length predictor on this layout")
    print(json.dumps(trials(*sample), indent=2))
