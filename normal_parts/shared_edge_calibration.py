"""Estimate a classifier cutoff from separate normal images with simulated edits."""

import argparse
import json
import math
from pathlib import Path

import cv2 as cv
import torch

from . import shared_edges as shared
from .data import load_normals


@torch.no_grad()
def scores(model, pair):
    net, mu, sd = model
    return tuple(net((x - mu) / sd).flatten() for x in pair)


def threshold(pair):
    clean, changed = pair
    if not len(clean) or clean.shape != changed.shape:
        raise ValueError("Expected matched examples")
    values, order = torch.sort(torch.cat(pair))
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite scores")
    # Count improvements over assigning every sample to the edited class.
    gain = torch.where(order < len(clean), 1, -1).cumsum(0)
    # A threshold cannot separate tied scores.
    gain[:-1][values[1:] == values[:-1]] = -len(values)
    return float(values[gain.argmax()])


def report(model, calibration, test):
    train = scores(model, calibration)
    clean, changed = scores(model, test)
    cut = threshold(train)

    def counts(t):
        return [int((clean <= t).sum()), int((changed > t).sum())]

    return {
        "limit": cut,
        "count": len(clean),
        "zero": counts(0.0),
        "calibrated": counts(cut),
    }


def collect(roots):
    regions, sets = shared.training_sets(roots)
    results = {}
    for root, masks in regions.items():
        models = shared.exclude(sets, root)
        normal = load_normals(root / "train/good")[::5].copy()
        test = load_normals(root / "validation/good")
        entries = []
        for mask in masks:
            calibration = shared.sample(normal, mask, seed=91, amount=256)
            sample = shared.sample(test, mask, seed=13, amount=256)
            entries.append(
                {s: report(model, calibration, sample) for s, model in models.items()}
            )
        results[root.name] = entries
        del normal, test
    return results


def verify(transfer, calibration):
    """Match independently collected control counts before comparing cutoffs."""
    if transfer.keys() != calibration.keys():
        raise ValueError("Product set changed")
    for p, regions in transfer.items():
        for i, (ref, entry) in enumerate(zip(regions, calibration[p], strict=True)):
            if entry.keys() != ref["runs"].keys() or set(entry) != {"42", "7"}:
                raise ValueError("Seed set changed")
            for s, row in entry.items():
                n = row["count"]
                if [n, *row["zero"]] != ref["runs"][s]["held"][:3]:
                    raise ValueError("Excluded model control changed")
                if (
                    not math.isfinite(row["limit"])
                    or n <= 0
                    or len(row["calibrated"]) != 2
                    or any(
                        type(v) is not int or not 0 <= v <= n for v in row["calibrated"]
                    )
                ):
                    raise ValueError("Invalid calibrated counts")
                yield (
                    p,
                    i,
                    s,
                    50 * sum(row["zero"]) / n,
                    50 * sum(row["calibrated"]) / n,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            collect(parser.parse_args().roots), separators=(",", ":"), allow_nan=False
        )
    )
