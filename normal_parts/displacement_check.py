"""Compare directional decisions on held-out, two-source material profiles."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .displacement import fit, margins
from .interface_profile_check import paired


def compare(train, validation, levels, counts, seed):
    """Fit on training profiles and calibrate with alternate validation images."""
    split = int((levels < 0).sum())
    calibration = validation[::2]
    held = validation[1::2]
    net, limit = fit(torch.tensor(train), torch.tensor(calibration), split, seed)

    def coverage(rows):
        return np.stack(
            [
                rows[:, j, :] @ (counts * mask) / counts[mask].sum()
                for j, mask in enumerate((levels < 0, levels > 0))
            ],
            axis=1,
        )

    normal = coverage(calibration).mean(0)

    def check(rows, expected):
        # The old rule identifies the depleted material. Convert its output to
        # the direction of expansion and count double alarms as ambiguous.
        old = (coverage(rows) < normal - 0.18)[:, ::-1]
        new = margins(net, torch.tensor(rows, dtype=torch.float32)) > limit
        answer = np.array(expected)
        result = {"total": len(answer)}
        for key, hits in (("coverage", old), ("neural", new)):
            decision = np.where(
                hits.sum(1) == 1, hits.argmax(1), np.where(hits.any(1), -2, -1)
            )
            result[key] = {
                "correct": int((decision == answer).sum()),
                "silent": int((decision == -1).sum()),
                "ambiguous": int((decision == -2).sum()),
            }
        return result

    result = {"limit": limit.tolist(), "normal": check(held, [-1] * len(held))}
    for kind in ("shift", "single"):
        for fraction in (0.05, 0.10, 0.20, 0.30):
            rows, expected = [], []
            for i, first in enumerate(held):
                second = held[(i + 1) % len(held)]
                for cut in (fraction, 1 - fraction):
                    for same in (None,) if kind == "shift" else (0, 1):
                        rows.append(paired(first.T, second.T, split, cut, same).T)
                        expected.append(
                            int(cut * len(levels) < split) if same is None else same
                        )
            result[f"{kind}_{fraction}"] = check(np.stack(rows), expected)
    return result


def controls(group, train, validation, seed):
    from .interface_profile import InterfaceProfile
    from .material_interface import distance

    a, b = group
    support = a | b
    z = np.rint((distance(a) - distance(b))[support]).astype(int)
    levels, bins, counts = np.unique(z, return_inverse=True, return_counts=True)

    def pack(rows):
        return np.stack(
            [InterfaceProfile.profile(p, support, bins).numpy() for p in rows]
        )

    return compare(pack(train), pack(validation), levels, counts, seed)


if __name__ == "__main__":
    from .interface_profile_check import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    print(json.dumps(run(args.root, args.seed, measure=controls), allow_nan=False))
