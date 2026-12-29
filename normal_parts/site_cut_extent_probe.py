"""Measure outline accuracy on paired synthetic shadows with unchanged alarms."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import site_radial_cut as radial
from .data import load_normals
from .site_cut_choice import examples
from .site_cut_extent import CutExtent


def evaluate(model, parts, fade, seed=593):
    rows = []
    healthy = alarms = 0
    for positive, active, features, dice in examples(model, parts, fade, seed):
        if not positive:
            healthy += 1
            alarms += int(active)
            continue
        selected = model.choice.choose(features) if model.choice else 0
        rows.append(np.r_[dice, dice[selected]] if active else np.zeros(4))
    return len(rows), healthy, alarms, np.mean(rows, axis=0).round(3).tolist()


def probe(root):
    train, validation, test = [
        load_normals(root / split / "good") for split in ("train", "validation", "test")
    ]
    for seed in (42, 7):
        model = CutExtent.learn(train, validation, seed)
        if model is None:
            print(root.name, seed, "abstain")
            continue
        parts = radial.strips(test, model.base.support)
        for fade in (0, 2, 6):
            print(root.name, seed, fade, evaluate(model, parts, fade), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    probe(parser.parse_args().root)
