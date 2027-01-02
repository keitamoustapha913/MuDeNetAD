"""Discover comparable regions and predict their contents from their peers."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn

from localization_metrics import load_mask

from . import shared_patch_joint as joint


def parts(field, level):
    _, _, stats, centers = cv.connectedComponentsWithStats((field > level).astype("B"))
    area = stats[1:, -1]
    ids = area > 0.35 * area.max(initial=0)
    return centers[1:][ids], area[ids]


def discover(fields):
    start = cv.threshold(fields.reshape(-1, fields.shape[-1]), 0, 255, cv.THRESH_OTSU)[
        0
    ]
    best = None
    for level in np.linspace(start, 255, 9)[:-1]:
        groups = [parts(x, level) for x in fields]
        counts = np.bincount([len(x) for x, _ in groups])
        n = counts.argmax()
        if n < 2 or counts[n] < 0.9 * len(fields):
            continue
        valid = [(x, a) for x, a in groups if len(x) == n]
        ratio = np.median([a.min() / a.max() for _, a in valid])
        if ratio < 0.7 or (best and len(valid) <= best[0]):
            continue
        best = len(valid), level, np.stack([x for x, _ in valid])
    return best


def match(points, seed):
    centers = points[np.random.default_rng(seed).integers(len(points))]
    for _ in range(20):
        rows = []
        for xy in points:
            dist = ((centers[:, None] - xy) ** 2).sum(-1)
            rows.append(xy[linear_sum_assignment(dist)[1]])
        updated = np.mean(rows, 0)
        if np.allclose(updated, centers):
            break
        centers = updated
    return centers


def partition(shape, centers):
    y, x = np.indices(shape)
    return np.argmin([(x - a) ** 2 + (y - b) ** 2 for a, b in centers], axis=0)


def amounts(fields, level, regions, n):
    return np.stack(
        [np.bincount(regions[x > level], minlength=n) for x in fields]
    ).astype("f")


def hidden(x):
    mask = torch.eye(x.shape[1])
    return torch.cat([x[:, None, :] * (1 - mask), mask.expand(len(x), -1, -1)], -1)


@torch.random.fork_rng(devices=[])
def expected(values, nt, seed, shuffle=False):
    torch.manual_seed(seed)
    x = torch.from_numpy(values)
    net = nn.Sequential(nn.Linear(2 * x.shape[1], 32), nn.SiLU(), nn.Linear(32, 1))
    inputs = hidden(x)
    target = x[:nt]
    if shuffle:
        target = target[torch.randperm(nt)]
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(300):
        loss = (net(inputs[:nt]).squeeze(-1) - target).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return net(inputs).squeeze(-1).numpy()


def predictors(values, nt, seed):
    yield "average", np.broadcast_to(values[:nt].mean(0), values.shape)
    yield "others", (values.sum(1, keepdims=True) - values) / (values.shape[1] - 1)
    yield "shuffled", expected(values, nt, seed, True)
    yield "network", expected(values, nt, seed)


def warnings(values, pred, held):
    error = values - pred
    return (error < error[:held].min()), (error > error[:held].max())


def outline(region, fg, low, high):
    return low[region] | (high[region] & fg)


def choose(errors):
    return min(("average", "network"), key=errors.__getitem__)


def localize(region, fg, low, high, minimum):
    # A shortage can still leave a visible object. Preserve the region if absent.
    out = np.zeros_like(fg)
    for j in np.flatnonzero(low | high):
        cell = region == j
        observed = fg & cell
        if observed.sum() < minimum[j] / 2:
            out |= cell
        else:
            x, y, w, h = cv.boundingRect(observed.astype("B"))
            out[y : y + h, x : x + w] |= cell[y : y + h, x : x + w]
    return out


def chroma(path):
    return np.ptp(joint.m.read(path, 320), axis=-1)


def evaluate(root, train, choice, seeds, stream):
    nt = len(train)
    support, level, points = choice
    n = points.shape[1]
    valid = sorted(root.glob("validation/good/*.png"))
    held = nt + len(valid)
    paths = sorted(root.glob("test/*/*.png"))
    fields = np.concatenate([train, np.stack([chroma(p) for p in valid + paths])])
    states = {}
    for seed in seeds:
        regions = partition(fields.shape[1:], match(points, seed))
        mass = amounts(fields, level, regions, n)
        scale = mass[:nt].mean(0).clip(1)
        values = mass / scale
        checks = {}
        errors = {}
        for name, pred in predictors(values, nt, seed):
            err = np.abs(values[nt:held] - pred[nt:held]).mean()
            yield f"{root.name} {name}_{seed} count {n} support {support} level {level:.3f} validation_mae {err:.5f}"
            errors[name] = err
            checks[name] = warnings(values, pred, held)
        method = choose(errors)
        yield f"{root.name} selected_{seed} {method}"
        states[seed] = regions, checks, method, mass[:held].min(0)
    records = {}
    it = iter(stream)
    for i, path in enumerate(paths, held):
        label = path.parent.name
        for seed in seeds:
            p, s, a, b = next(it)
            if (p, s) != (path, seed):
                raise ValueError("surface order mismatch")
            surface = a | b
            if seed == seeds[0]:
                gt = (
                    np.zeros_like(surface)
                    if label == "good"
                    else load_mask(root, label, path, surface.shape)
                )
            regions, checks, method, minimum = states[seed]
            masks = {"prior": surface}
            for name, (low, high) in checks.items():
                out = outline(regions, fields[i] > level, low[i], high[i])
                mask = (
                    cv.resize(
                        out.astype("B"),
                        surface.shape[::-1],
                        interpolation=cv.INTER_NEAREST,
                    )
                    > 0
                )
                masks[name] = mask
                masks[name + "_first"] = mask if mask.any() else surface
            low, high = checks[method]
            masks["selected"] = masks[method + "_first"]
            if method == "network":
                local = localize(regions, fields[i] > level, low[i], high[i], minimum)
                bounded = (
                    cv.resize(
                        local.astype("B"),
                        surface.shape[::-1],
                        interpolation=cv.INTER_NEAREST,
                    )
                    > 0
                )
                masks["bounded"] = bounded if bounded.any() else surface
            else:
                masks["bounded"] = masks["selected"]
            for key, mask in masks.items():
                records.setdefault((seed, key), []).append(
                    (label, joint.m.statistics(mask, gt))
                )
    if next(it, None) is not None:
        raise ValueError("extra surface predictions")
    for group in ("logical", "structural", "combined"):
        subset = {
            key: [
                stats
                for label, stats in rows
                if group == "combined" or label in ("good", group + "_anomalies")
            ]
            for key, rows in records.items()
        }
        for (seed, key), rows in subset.items():
            yield f"{root.name} {key}_{seed} {group} {joint.m.summarize(rows, subset[seed, 'prior'])}"


def run(roots, seeds=(42, 7), provider=None):
    if provider is None:
        refs, models = joint.train(roots, seeds)

        def provider(root):
            return joint.surfaces(root, refs[roots.index(root)], models)

    for root in roots:
        train = np.stack(
            [chroma(p) for p in sorted(root.glob("train/good/*.png"))[:96]]
        )
        choice = discover(train)
        if choice is None:
            yield f"{root.name} inactive"
            continue
        yield from evaluate(root, train, choice, seeds, provider(root))


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in run(list(map(Path, sys.argv[1:]))):
        print(line, flush=True)
