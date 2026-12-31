"""Audit mask refinement on simulated validation edits and real region alarms."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import region_depth as rd
from . import rough_refinement as refine
from .data import read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS


def simulated(root, nets):
    rng = np.random.default_rng(2026)
    rows = []
    for patch in refine.patches(root, "validation", 4):
        image, mask, truth = refine.edit_patch(patch, rng)
        if not truth.any() or not mask.any():
            raise ValueError("Empty simulated mask")
        moved = refine.refine(nets, image, mask)
        rows.append([count(m, truth) for m in (mask, moved)])
    return rows


def review(root, trained, pooled, transfer):
    mask, fields, limits, _ = trained
    test = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            scores = rd.decisions(fields(image), limits).max(1)
            if scores.max() <= 1:
                continue
            truth = (
                np.zeros_like(mask, bool)
                if group == "good"
                else load_mask(root, group, path, mask.shape)
            )
            rows = []
            for score in scores:
                rough = rd.candidates(score, mask)
                if rough is None:
                    rows.append(None)
                    continue
                rows.append(
                    [
                        count(m, truth)
                        for m in (
                            rough,
                            refine.refine(pooled, image, rough),
                            refine.refine(transfer, image, rough),
                            refine.refine(transfer, cv.blur(image, (51, 51)), rough),
                        )
                    ]
                )
            test[group + "/" + path.stem] = rows
    return test


def collect(roots):
    samples = {r: refine.patches(r) for r in roots}
    pooled = refine.models([p for group in samples.values() for p in group])
    result = {}
    for root in roots:
        data = {"simulated": simulated(root, pooled), "test": None}
        trained = rd.learn(root)
        if trained is not None:
            others = [p for r, group in samples.items() if r != root for p in group]
            if not others:
                raise ValueError("Transfer requires other training products")
            transfer = refine.models(others)
            data["test"] = review(root, trained, pooled, transfer)
            data["held_out"] = simulated(root, transfer)
        result[root.name] = data
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            collect(parser.parse_args().roots), allow_nan=False, separators=(",", ":")
        )
    )
