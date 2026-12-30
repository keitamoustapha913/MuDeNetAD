"""Recover several missing roles by jointly denoising partial healthy layouts."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn

from localization_metrics import load_mask

from .data import load_normals, read
from .logical_scan_check import count
from .role_motion import foreground, variable_pixels
from .role_vacancy_check import GROUPS
from .shared_completion import LayoutMemory
from .shared_completion_check import locate
from .vacancy import Vacancy, descriptors

METHODS = ("fixed", "joint", "checked")


def assign(visible, centers):
    if len(visible) > len(centers):
        raise ValueError("Too many visible landmarks")
    ordered = np.zeros_like(centers, dtype=float)
    present = np.zeros(len(centers), bool)
    _, roles = linear_sum_assignment(cdist(visible, centers))
    ordered[roles] = visible
    present[roles] = True
    return ordered, present


def encode(points, known):
    return torch.cat([points * known[..., None], known[..., None]], -1).flatten(1)


@torch.random.fork_rng(devices=[])
def fit(memory, seed):
    torch.manual_seed(seed)
    layouts = torch.tensor(memory.layouts, dtype=torch.float32)
    n, k, _ = layouts.shape
    net = nn.Sequential(
        nn.Linear(3 * k, 64),
        nn.SiLU(),
        nn.Linear(64, 64),
        nn.SiLU(),
        nn.Linear(64, 2 * k),
        nn.Unflatten(1, (k, 2)),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(500):
        examples = layouts[torch.randint(n, (128,))]
        known = torch.rand(128, k) < torch.rand(128, 1)
        pred = net(encode(examples, known))
        loss = ((pred - examples).square() * (~known)[..., None]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def complete(memory, net, visible):
    positions, known = assign(visible, memory.centers)
    if not known.any():
        return memory.centers.copy(), ~known
    x = torch.tensor((positions - memory.centers) / memory.scale, dtype=torch.float32)
    delta = net(encode(x[None], torch.tensor(known[None])))[0].numpy()
    estimate = memory.centers + delta * memory.scale
    estimate[known] = positions[known]
    return estimate, ~known


def geometry(memory, validation, fields, shape):
    centers = memory.centers
    held = np.stack([assign(a, centers)[0] for a in validation])
    train = memory.layouts * memory.scale + centers
    y, x = np.indices(shape)
    owner = np.argmin(
        cdist(np.column_stack([x.ravel(), y.ravel()]), centers), 1
    ).reshape(shape)
    variable = variable_pixels(fields, shape)
    extra = []
    for r, c in enumerate(centers):
        radius = np.percentile(cdist(held[:, r], train[:, r]), 95)
        extra.append(
            variable & (owner == r) & ((x - c[0]) ** 2 + (y - c[1]) ** 2 < radius**2)
        )
    return owner, extra


def evidence(vacancy, field, center, r):
    grid = np.float32((vacancy.coords + center) * vacancy.scale - 0.5)
    crop = cv.remap(field, grid, None, cv.INTER_LINEAR)
    return np.quantile(crop[vacancy.masks[r]], 0.95)


def calibrate(vacancy, memory, val, validation):
    scores = []
    for im, a in zip(val, validation, strict=True):
        field = vacancy.score(descriptors(im))
        positions, _ = assign(a, memory.centers)
        scores.append([evidence(vacancy, field, c, r) for r, c in enumerate(positions)])
    return np.min(scores, 0)


def propose(vacancy, memory, net, geometry, limits, im, visible):
    centers, missing = complete(memory, net, visible)
    owner, extra = geometry
    field = vacancy.score(descriptors(im))
    masks = np.zeros((len(METHODS), *im.shape[:2]), bool)
    for r in np.flatnonzero(missing):
        for j, c in enumerate((memory.centers[r], centers[r])):
            mask = vacancy.project(owner.shape, c, vacancy.masks[r])
            part = (mask & (owner == r)) | extra[r]
            masks[j] |= part
            if j and evidence(vacancy, field, c, r) < limits[r]:
                masks[2] |= part
    return masks


def evaluate(root, d, vacancy, memory, fields, val, seed):
    validation = d["val"][:, :-1, :2]
    shapes = geometry(memory, validation, fields, val.shape[1:3])
    limits = calibrate(vacancy, memory, val, validation)
    net = fit(memory, seed)
    result = {}
    for group in GROUPS:
        paths = sorted((root / "test" / group).glob("*.png"))
        for path, a in zip(paths, d[group], strict=True):
            visible = a[a[:, 2] >= vacancy.threshold, :2]
            missing = len(memory.centers) - len(visible)
            if missing < 2:
                continue
            im = read(path)
            masks = propose(vacancy, memory, net, shapes, limits, im, visible)
            truth = (
                np.zeros(im.shape[:2], bool)
                if group == "good"
                else load_mask(root, group, path, im.shape[:2])
            )
            result[group + "/" + path.stem] = [
                missing,
                int(truth.sum()),
                [count(mask, truth)[1:] for mask in masks],
            ]
    return result


def run(roots, seed, cache=None):
    results = {}
    for i, root in enumerate(roots):
        d = locate(root, seed) if cache is None else cache[i]
        train = load_normals(root / "train/good")
        val = load_normals(root / "validation/good")
        vacancy = Vacancy.learn(
            train, val, d["train"], d["val"], float(d["radius"]), seed
        )
        if vacancy is None:
            results[root.name] = None
            continue
        memory = LayoutMemory.learn(d["train"][:, :-1, :2])
        results[root.name] = evaluate(
            root, d, vacancy, memory, foreground(train, vacancy), val, seed
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(run(args.roots, args.seed), allow_nan=False, separators=(",", ":"))
    )
