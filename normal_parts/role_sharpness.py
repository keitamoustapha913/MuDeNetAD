"""Calibrate how strongly a transferred scorer should prefer its leading roles."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from .role_choice import strongest
from .set_completion import hide_one
from .shared_completion_results import measure
from .soft_layout import evidence
from .soft_layout_check import run


def position(logits, candidates, gain):
    weights = (gain * logits).softmax(1)
    return (weights[..., None] * candidates).sum(1)


def calibrate(logits, candidates, target):
    """Choose the least sharpening that minimizes normal deletion error."""
    if not len(logits) or not torch.isfinite(logits).all():
        raise ValueError("Expected finite validation logits")
    target = torch.as_tensor(target)
    return min(
        (2**i for i in range(8)),
        key=lambda gain: (
            (position(logits, candidates, gain) - target).square().sum().item()
        ),
    )


@torch.no_grad()
def experiment(training, seed, held, memory, validation):
    """The calling harness trains held exclusively on the other products."""
    visible, target = hide_one(validation)
    val = evidence(memory, visible)
    gain = calibrate(held.logits(val.features).squeeze(-1), val.predictions, target)
    control = calibrate(-val.occupancy(), val.predictions, target)

    @torch.no_grad()
    def predict(x):
        data = evidence(memory, x)
        logits = held.logits(data.features).squeeze(-1)
        return {
            "held": held.predict(data),
            "strongest": strongest(held, data),
            "mass": data.hard(),
            "calibrated_mass": position(
                -data.occupancy(), data.predictions, control
            ).numpy(),
            "calibrated": position(logits, data.predictions, gain).numpy(),
        }

    return predict, {"gain": gain, "mass_gain": control}


def summarize(records):
    out = {}
    for product, row in records.items():
        errors = row["good"]["errors"]
        out[product] = {
            "gain": row["gain"],
            "mass_gain": row["mass_gain"],
            "deletions": row["good"]["count"],
            "rmse": errors,
        }
        if "vacancy" in row:
            out[product]["vacancy"] = {k: measure(row["vacancy"], k) for k in errors}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    records = run(args.roots, args.seed, experiment=experiment)
    print(json.dumps(summarize(records), allow_nan=False, indent=2))
