"""Audit support errors separately from whole-image link alarms."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .site_border_link import BorderLink, reach
from .site_link_edit import SupportPrediction
from .site_mass_geometry_check import summarize


def evaluate(model, pred, images, paths, truth, seed):
    choices = {
        "base": None,
        "color": SupportPrediction(pred.models[:1], bounded=False),
        "both": SupportPrediction(pred.models, bounded=False),
        "bounded": pred,
    }
    rows = {key: [] for key in choices}
    types = []
    partial = []
    for im, path, target in zip(images, paths, truth, strict=True):
        global_fault = (reach(model.bridge, im) < model.minimum).all()
        group = path.parent.name
        partial.append(group != "structural_anomalies" and not target.all())
        for key, net in choices.items():
            options = model.bridge.options(im, support_model=net)
            if key == "base":
                types.append(
                    group == "logical_anomalies"
                    and "type" in options
                    and not global_fault
                )
            mask = (
                np.ones_like(target)
                if global_fault
                else next(iter(options.values()), np.zeros_like(target))
            )
            rows[key].append(
                (
                    group == "good",
                    group == "logical_anomalies",
                    mask.sum(),
                    target.sum(),
                    (mask & target).sum(),
                )
            )
    for key, group in rows.items():
        print(
            seed,
            key,
            summarize(group),
            "partial",
            summarize(np.array(group)[partial]),
            flush=True,
        )
        if any(types):
            print(
                seed,
                key,
                "size subset",
                sum(types),
                summarize(np.array(group)[types]),
                flush=True,
            )
    return rows


def check(root, *, bridges=None):
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    paths = sorted(root.glob("test/*/*.png"))
    result = {}
    for seed in (42, 7):
        model = BorderLink.learn(train, val, seed)
        if model is None:
            print(root.name, seed, "declined", flush=True)
            continue
        pred = SupportPrediction.learn(model.bridge, train, val, seed)
        if pred is None:
            continue
        if bridges is not None:
            bridges[seed] = model.bridge
        images = [read(p) for p in paths]
        truth = [
            load_mask(root, p.parent.name, p, im.shape[:2])
            if p.parent.name != "good"
            else np.zeros(im.shape[:2], bool)
            for p, im in zip(paths, images, strict=True)
        ]
        result[seed] = evaluate(model, pred, images, paths, truth, seed)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in parser.parse_args().roots:
        check(root)
