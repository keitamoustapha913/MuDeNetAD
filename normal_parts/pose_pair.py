"""Align mobile parts by their shared section before classifying the free ends."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import endpoint_direction, pose_shortfall
from . import pose_inventory as pose
from .data import read
from .length_alignment import render
from .logical_scan_check import count
from .pose_shortfall import SEEDS
from .role_vacancy_check import GROUPS


@torch.no_grad()
def prefix(gray, proposal, sizes, reference, net):
    """Search both directions while excluding the disputed extension from alignment."""
    kind, _, origin, axis, _ = proposal
    center = origin + axis * sizes[kind] / 2
    t, u, v = np.mgrid[-3:4, -3:4, -6:7].reshape(3, -1)
    theta = np.arctan2(axis[1], axis[0]) + t * np.pi / 72
    ax = np.stack([np.cos(theta), np.sin(theta)], 1)
    ax = np.vstack([ax, -ax])
    along = np.tile(v, 2)[:, None] * np.ptp(sizes) / 8 - sizes[0] / 2
    across = np.tile(u, 2)[:, None] * sizes.min() / 36
    origins = center + ax * along + ax[:, ::-1] * [1, -1] * across
    patches = pose.crop(gray, origins, ax, sizes.min())
    similarity = endpoint_direction.correlation(patches, reference.mean(0), 0.9)
    # Fit the observed section in each direction, then ask which end looks
    # like the start of a complete part. Keep correlation alone as a control.
    indices = np.array(
        [i * len(row) + row.argmax() for i, row in enumerate(np.split(similarity, 2))]
    )
    logits = net(
        torch.tensor(patches[indices, None, :, :18], dtype=torch.float32) / 128 - 1
    ).flatten()
    return [
        (similarity[j], origins[j], ax[j], patches[j])
        for j in (similarity.argmax(), indices[logits.argmax().item()])
    ]


def traces(gray, proposal, sizes):
    """Sample possible long axes around a proposed pose."""
    kind, _, origin, axis, _ = proposal
    center = origin + axis * sizes[kind] / 2
    t, u, v = np.mgrid[-4:5, -2:3, -5:6].reshape(3, -1)
    theta = np.arctan2(axis[1], axis[0]) + t * np.pi / 72
    ax = np.stack([np.cos(theta), np.sin(theta)], 1)
    start = (
        center
        + ax * (v[:, None] * np.ptp(sizes) / 6 - sizes[-1] / 2)
        + ax[:, ::-1] * [1, -1] * u[:, None] * sizes.min() / 30
    )
    grid = (
        start[:, None]
        + ax[:, None] * np.linspace(0.025, 0.975, 60)[None, :, None] * sizes[-1]
    )
    return cv.remap(gray, grid.astype("f"), None, cv.INTER_LINEAR)


def support(gray, proposal, sizes):
    """Measure the weakest stretch along the best plausible long axis."""
    stripe = traces(gray, proposal, sizes).astype("f")
    smooth = cv.blur(stripe, (5, 1))
    return float(smooth.min(1).max())


def evidence(gray, observations, sizes):
    return {
        s: max(support(gray, q, sizes) for q in v[:2])
        for s, v in observations.items()
        if len(v) >= 2
    }


def outlines(gray, poses, sizes, reference, span, net):
    choices = [prefix(gray, q, sizes, reference, net) for q in poses[:2]]
    return [
        render(parts, sizes, [0, 0], [1, 1], span, gray.shape)
        for parts in zip(*choices, strict=True)
    ]


def proposals(gray, observations, params):
    sizes, reference, span, nets, limits = params
    values = evidence(gray, observations, sizes)
    masks = {}
    for s, value in values.items():
        if value >= limits[s]:
            continue
        masks[s] = outlines(gray, observations[s], sizes, reference, span, nets[s])
    return values, masks


def calibrate(images, rows, sizes, reference, span, normal):
    examples = endpoint_direction.examples(images, rows, sizes)
    if examples is None or any(not any(s in row for row in normal) for s in SEEDS):
        return None
    nets = {s: endpoint_direction.fit(*examples, s) for s in SEEDS}
    limits = {s: min(row[s] for row in normal if s in row) for s in SEEDS}
    return sizes, reference, span, nets, limits


def learn(root):
    trained = pose_shortfall.learn(root)
    if trained is None:
        return None
    observe, _, training, validation = trained
    images, rows, sizes, _, reference, span = pose.prepare(root)
    held = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    normal = [
        evidence(cv.cvtColor(im, cv.COLOR_BGR2GRAY), obs, sizes)
        for im, obs in zip(images + held, training + validation, strict=True)
    ]
    params = calibrate(images, rows, sizes, reference, span, normal)
    if params is None:
        return None
    return observe, params, normal


def inspector(root, seed):
    trained = learn(root)

    def predict(image, previous):
        if previous.any() or trained is None:
            return previous
        observe, params, _ = trained
        _, masks = proposals(
            cv.cvtColor(image, cv.COLOR_BGR2GRAY), observe(image), params
        )
        return masks[seed][-1] if len(masks) == len(SEEDS) else previous

    return predict


def record(root, trained):
    if trained is None:
        return None
    observe, params, normal = trained
    output = {"normal": normal, "test": {}}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
            values, masks = proposals(gray, observe(image), params)
            candidates = {}
            if masks:
                truth = (
                    np.zeros_like(gray, bool)
                    if group == "good"
                    else load_mask(root, group, path, gray.shape)
                )
                candidates = {
                    s: [count(mask, truth) for mask in pair]
                    for s, pair in masks.items()
                }
            output["test"][group + "/" + path.stem] = [values, candidates]
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    roots = parser.parse_args().roots
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    print(
        json.dumps(
            {r.name: record(r, learn(r)) for r in roots},
            separators=(",", ":"),
            allow_nan=False,
        )
    )
