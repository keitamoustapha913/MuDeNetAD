"""Refit the full detector and test join masks on real and simulated offsets."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .join_extent import JoinDetector, JoinExtent, inputs, profile
from .logical_scan_check import count
from .role_vacancy_check import GROUPS


@torch.no_grad()
def probe(net, traces):
    x = traces.repeat(2, 1, 1)
    n = x.shape[-1]
    u = torch.arange(n)[None]
    start = n // 3
    d = torch.tensor([0.5, -0.5]).repeat_interleave(len(traces))[:, None]
    result = {}
    for name, length in [("step", 0), ("overlap", 6), ("temporary", 2), ("intact", 0)]:
        batch = x.clone()
        band = (u >= start) & (u < start + length)
        if name == "temporary":
            batch[:, 1] += band * d
        elif name != "intact":
            batch[:, 1] += d * ((u >= start + length).float() + 0.5 * band.float())
            batch[:, 0] += band * d.abs()
        z, a, b = net(inputs(batch)).unbind(1)
        selected = z > 0
        record = {"alarms": int(selected.any(1).sum()), "total": len(batch)}
        if name in ("step", "overlap"):
            # Integrate interval lengths in units of the normal width.
            margin = 1 if length else 2
            truth = (u >= start - margin) & (u < start + length + margin)
            center = x[:, 1] - batch[:, 1]
            lo = center + d.clamp_max(0) - 0.5
            hi = center + d.clamp_min(0) + 0.5
            radius = batch[:, 0].clamp_min(1) / 2
            for key, lower, upper in [("observed", -radius, radius), ("learned", a, b)]:
                hits = (
                    (torch.minimum(upper, hi) - torch.maximum(lower, lo)).clamp_min(0)
                    * selected
                    * truth
                )
                area = (upper - lower).clamp_min(0) * selected + (hi - lo) * truth
                record[key] = float((2 * hits.sum(1) / area.sum(1)).mean())
        result[name] = record
    return result


def validation(model, val, seed):
    gap = model.model.gap
    samples = []
    for im in val:
        row = np.column_stack(model.detector.locate(im))
        m = gap.sample(im, row)[1]
        samples.append(profile(m[:, gap.section], gap.width))
    traces = torch.tensor(np.stack(samples))
    long_model = JoinExtent.learn(gap, seed, brief=False)
    return {
        "brief": probe(model.model.net, traces),
        "long": probe(long_model.net, traces),
    }


def run(root, seed):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    model = JoinDetector.learn(train, val, seed)
    if model.model is None:
        raise ValueError("No linked profile")
    controls = {
        key: replace(model, model=JoinExtent.learn(model.model.gap, seed, margin=m))
        for key, m in (("narrow", 0), ("wide", 2))
    }
    for trial in (11, 19, 37):
        controls[f"refit_{trial}"] = replace(
            model, model=JoinExtent.learn(model.model.gap, trial)
        )
    images = {}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            before = model.prior.predict(im)
            masks = model.refinements(im, before)
            for key, control in controls.items():
                proposal = control.refinements(im, before)
                if "learned" in proposal:
                    masks[key] = proposal["learned"]
            truth = (
                load_mask(root, group, path, im.shape[:2])
                if group != "good"
                else np.zeros(im.shape[:2], bool)
            )
            images[group + "/" + path.stem] = [
                count(before, truth),
                {k: count(m, truth) for k, m in masks.items()},
            ]
    return {"images": images, "probe": validation(model, val, seed)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps(run(args.root, args.seed), allow_nan=False, separators=(",", ":")))
