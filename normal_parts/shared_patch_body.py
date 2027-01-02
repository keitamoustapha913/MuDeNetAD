"""Learn color-independent support for a pair discovered through color."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from localization_metrics import load_mask

from . import shared_patch_balance as balance

m = balance.joint.m


def descriptors(gray, side):
    x = gray.astype("f") / 255
    rows = []
    for width in (side // 2, side, 2 * side):
        k = (width, width)
        mean = cv.blur(x, k)
        rows.extend([mean, np.maximum(0, cv.blur(x * x, k) - mean**2) ** 0.5])
        rows.extend(cv.blur((gray > cut).astype("f"), k) for cut in (32, 64, 96))
    return np.dstack(rows)


def examples(field, level, side, rng):
    fg = field > level
    support = cv.blur(fg.astype("f"), (side, side))
    positive = np.flatnonzero(support > 0.6)
    negative = np.flatnonzero(support == 0)
    if not len(positive) or not len(negative):
        return None
    return np.r_[rng.choice(positive, 128), rng.choice(negative, 128)]


@torch.random.fork_rng(devices=[])
def learn(grays, fields, level, side, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    rows = []
    for gray, field in zip(grays, fields, strict=True):
        ids = examples(field, level, side, rng)
        if ids is not None:
            rows.append(descriptors(gray, side).reshape(-1, 15)[ids])
    if not rows:
        raise ValueError("No solid foreground and background samples")
    x = torch.from_numpy(np.vstack(rows))
    y = torch.arange(len(x)) % 256 < 128
    net = nn.Sequential(nn.Linear(x.shape[-1], 24), nn.SiLU(), nn.Linear(24, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.025)
    for _ in range(160):
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x).flatten(), y.float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def bodies(mask, minimum):
    _, labels, stats, centers = cv.connectedComponentsWithStats(mask.astype("B"))
    return [
        (labels == j, centers[j], stats[j, -1])
        for j in np.argsort(-stats[:, -1])
        if j and stats[j, -1] >= minimum
    ]


def reference(rows, fields, level):
    fraction = []
    for row, field in zip(rows, fields, strict=True):
        if len(row) == 2:
            fraction.extend((field[mask] > level).mean() for mask, _, _ in row)
    if not fraction:
        raise ValueError("No healthy pairs")
    return min(fraction)


def correct(row, field, level, regions, centers, floor):
    result = np.zeros_like(field, bool)
    if not row:
        return result
    if len(row) == 1:
        mask, point, _ = row[0]
        j = regions[tuple(np.rint(point[::-1]).astype(int))]
        dx, dy = centers[1 - j] - centers[j]
        return (
            cv.warpAffine(
                mask.astype("B"),
                np.float32([[1, 0, dx], [0, 1, dy]]),
                field.shape[::-1],
                flags=cv.INTER_NEAREST,
            )
            > 0
        )
    if len(row) > 2:
        distances = np.linalg.norm(
            np.stack([p for _, p, _ in row])[:, None] - centers, axis=-1
        )
        keep = balance.linear_sum_assignment(distances)[0]
        return np.logical_or.reduce(
            [mask for j, (mask, _, _) in enumerate(row) if j not in keep]
        )
    fractions = [(field[mask] > level).mean() for mask, _, _ in row]
    if min(fractions) < floor:
        return row[np.argmin(fractions)][0]
    return row[0][0] | row[1][0]


def prepare(train, valid, choice, seeds):
    _, level, points = choice
    if points.shape[1] != 2:
        return {}
    fields = np.concatenate([train, valid])
    states = {}
    for seed in seeds:
        centers = balance.match(points, seed)
        regions = balance.partition(fields.shape[1:], centers)
        mass = balance.amounts(fields, level, regions, 2)
        scale = mass[: len(train)].mean(0).clip(1)
        values = mass / scale
        preds = dict(balance.predictors(values, len(train), seed))
        errors = {
            name: np.abs(values[len(train) :] - p[len(train) :]).mean()
            for name, p in preds.items()
        }
        if balance.choose(errors) == "network":
            states[seed] = centers, regions, scale
    return states


@torch.no_grad()
def segment(gray, net, side, minimum):
    feat = descriptors(gray, side)
    detected = net(torch.from_numpy(feat)).squeeze(-1).numpy() > 0
    return bodies(detected, minimum), bodies(feat[..., 7] > 0.75, minimum)


def anchor(mask, point, centers, field, fallback):
    """Shift the expected partner along the pair axis to the last visible material."""
    j = np.linalg.norm(centers - point, axis=-1).argmin()
    delta = centers[1 - j] - centers[j]
    length = np.linalg.norm(delta)
    if length == 0:
        return fallback
    direction = delta / length
    level = cv.threshold(field, 0, 255, cv.THRESH_OTSU)[0]
    xy = np.argwhere(field > level)[:, ::-1]
    distances = (xy - point) @ direction
    far = distances[distances > length / 2]
    if not len(far):
        return fallback
    delta = direction * np.percentile(far, 99)
    moved = (
        cv.warpAffine(
            mask.astype("B"),
            np.float32([[1, 0, delta[0]], [0, 1, delta[1]]]),
            field.shape[::-1],
            flags=cv.INTER_NEAREST,
        )
        > 0
    )
    return moved if moved.any() else fallback


def refinements(row, field, centers, side, local):
    radius = max(1, round(side / 4))
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), "B")

    def expand(mask):
        return cv.dilate(mask.astype("B"), kernel) > 0

    expanded = expand(local)
    tethered = expanded
    if len(row) == 1:
        tethered = expand(anchor(row[0][0], row[0][1], centers, field, local))
    linked = tethered
    if len(row) == 2 and all((mask & local).any() for mask, _, _ in row):
        level = cv.threshold(field, 0, 255, cv.THRESH_OTSU)[0]
        linked = tethered | (field > level)
    return {"expanded": expanded, "tethered": tethered, "linked": linked}


def study(
    root,
    paths,
    fields,
    grays,
    nt,
    held,
    level,
    states,
    stream,
    images=None,
    review=None,
):
    models = {}
    reviewers = {}
    for seed, (centers, regions, scale) in states.items():
        mass = balance.amounts(fields, level, regions, 2)
        values = mass / scale
        low, high = balance.warnings(values, balance.expected(values, nt, seed), held)
        side = max(3, round(np.sqrt(np.median(scale)) / 3))
        minimum = np.median(scale) / 2
        net = learn(grays[:nt], fields[:nt], level, side, seed)
        rows = [segment(gray, net, side, minimum) for gray in grays[:held]]
        floors = []
        for name, method in zip(
            ("network", "density"), zip(*rows, strict=True), strict=True
        ):
            floor = reference(method, fields[:held], level)
            floors.append(floor)
            if review is None:
                yield f"{root.name} {name}_{seed} side {side} pairs {sum(len(r) == 2 for r in method)}/{held} floor {floor:.5f}"
        if review is not None:
            reviewers[seed] = review(images[:held], [r[0] for r in rows], nt, seed)
        models[seed] = low, high, mass[:held].min(0), net, side, minimum, floors
    records = {}
    for i, path in enumerate(paths, held):
        label = path.parent.name
        for seed, (centers, regions, _) in states.items():
            p, s, a, b = next(stream)
            if (p, s) != (path, seed):
                raise ValueError("Surface order mismatch")
            surface = a | b
            if seed == next(iter(states)):
                gt = (
                    np.zeros_like(surface)
                    if label == "good"
                    else load_mask(root, label, path, surface.shape)
                )
            low, high, small, net, side, minimum, floors = models[seed]
            field = fields[i]
            prior = balance.localize(regions, field > level, low[i], high[i], small)
            masks = dict.fromkeys(
                (
                    "prior",
                    "both",
                    "network",
                    "density",
                    "expanded",
                    "tethered",
                    "linked",
                    "density_linked",
                ),
                prior,
            )
            if prior.any() or review is not None:
                rows = segment(grays[i], net, side, minimum)
            if prior.any():
                if rows[0]:
                    masks["both"] = np.logical_or.reduce([r[0] for r in rows[0]])
                for name, row, floor in zip(
                    ("network", "density"), rows, floors, strict=True
                ):
                    local = correct(row, field, level, regions, centers, floor)
                    if local.any():
                        masks[name] = local
                if rows[0]:
                    masks.update(
                        refinements(rows[0], field, centers, side, masks["network"])
                    )
                if rows[1]:
                    masks["density_linked"] = refinements(
                        rows[1], field, centers, side, masks["density"]
                    )["linked"]
            if review is not None:
                masks = reviewers[seed](
                    images[i], rows[0], masks["linked"], surface.any()
                )
            for key, mask in masks.items():
                pred = (
                    cv.resize(
                        mask.astype("B"),
                        surface.shape[::-1],
                        interpolation=cv.INTER_NEAREST,
                    )
                    > 0
                    if mask.any()
                    else surface
                )
                records.setdefault((seed, key), []).append(
                    (label, m.statistics(pred, gt))
                )
    if next(stream, None) is not None:
        raise ValueError("Extra surfaces")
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
            yield f"{root.name} {key}_{seed} {group} {m.summarize(rows, subset[seed, 'prior'])}"


def run(roots, seeds=(42, 7), provider=None, review=None):
    if provider is None:
        refs, models = balance.joint.train(roots, seeds)

        def provider(root):
            return balance.joint.surfaces(root, refs[roots.index(root)], models)

    for root in roots:
        train = sorted(root.glob("train/good/*.png"))[:96]
        valid = sorted(root.glob("validation/good/*.png"))
        fields = np.stack([balance.chroma(p) for p in train])
        choice = balance.discover(fields)
        if choice is None or choice[2].shape[1] != 2:
            yield f"{root.name} inactive"
            continue
        states = prepare(
            fields, np.stack([balance.chroma(p) for p in valid]), choice, seeds
        )
        if not states:
            yield f"{root.name} inactive"
            continue
        paths = sorted(root.glob("test/*/*.png"))
        images = [m.read(p, 320) for p in train + valid + paths]
        grays = [cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in images]
        stream = (r for r in provider(root) if r[1] in states)
        yield from study(
            root,
            paths,
            np.stack([np.ptp(im, axis=-1) for im in images]),
            grays,
            len(train),
            len(train) + len(valid),
            choice[1],
            states,
            stream,
            images,
            review,
        )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in run(list(map(Path, sys.argv[1:]))):
        print(line, flush=True)
