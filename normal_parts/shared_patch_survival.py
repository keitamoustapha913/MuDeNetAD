"""Look for surviving material before declaring an entire inventory incorrect."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import shared_dense_unexplained as edge
from . import shared_patch_joint as joint
from .shared_arcs import project
from .shared_dense_arc_vote import candidates, longest, sample, sector


def learn_band(images, points, k):
    size = round(0.6 * k * images[0].shape[1] / 128)
    fields = []
    for im, xy in zip(images, points, strict=True):
        centers = (xy[:, ::-1] + 0.5) * np.array(im.shape[1::-1]) / [128, 96] - 0.5
        fields.append(sample(im, centers, size))
    return size, sector.bounds(np.stack(fields))


def measure(images, band, n, size):
    rows = []
    for im in images:
        xy, vote = candidates(im, band, n + 1)
        pad = n + 1 - len(vote)
        xy = np.pad(xy, ((0, pad), (0, 0)))
        rows.append((xy, np.pad(vote, (0, pad)), sample(im, xy, size)))
    return tuple(map(np.stack, zip(*rows, strict=True)))


def intrusion(fields, inner):
    # A bent rim can enter the opening from only a few directions.
    core = fields[:, :, : 2 * inner // 3].astype("f")
    width = max(1, core.shape[-1] // 32)
    padded = np.pad(core, ((0, 0), (0, 0), (0, 0), (0, width - 1)), mode="wrap")
    rays = np.lib.stride_tricks.sliding_window_view(padded, width, axis=-1).mean(-1)
    return rays.max((-1, -2))


def compact(measured, band, n, nt, held, seed, shape):
    centers, scores, fields = measured
    inner, _outer = band
    net = sector.fit(fields[:nt, :n], inner, seed)
    gaps = sector.predict(net, fields[:, :n]) > 0
    spans = np.array([[longest(a) for a in b] for b in gaps])
    plug = intrusion(fields[:, :n], inner)
    floor = scores[:held, n].max()
    limit = spans[:held].max()
    ceiling = plug[:held].max()
    for i in range(held, len(scores)):
        opening = broken = None
        if scores[i, n - 1] > floor:
            j = plug[i].argmax()
            if plug[i, j] > ceiling:
                opening = project(shape, centers[i, j], band)
            j = spans[i].argmax()
            if limit < spans[i, j] and gaps[i, j].mean() <= 2 / 3:
                broken = project(shape, centers[i, j], band, gaps[i, j])
        yield opening, broken


def residual(image, inside, points, first, radius):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    side = 2 * (radius // 4) + 1
    kernel = np.ones((side, side), "B")
    cover = cv.resize(
        first.astype("B"), gray.shape[::-1], interpolation=cv.INTER_NEAREST
    )
    available = inside & (cv.dilate(cover, kernel) == 0)
    mask = edge.residual(gray, available, points, [], [], [], radius)
    scores, labels, ids = edge.clusters(mask, kernel)
    if not len(ids):
        return np.zeros(2), None
    cluster = (labels == ids[0]) & mask
    filled = cv.morphologyEx(cluster.astype("B"), cv.MORPH_CLOSE, kernel) > 0
    return np.pad(scores, (0, 2 - len(scores))), edge.terminal(cluster, filled, radius)


def cutoff(scores):
    """Use the midpoint in log space between typical primary and surplus responses."""
    return float(np.sqrt(np.median(scores, axis=0).prod()))


def tips(images, area, centers, first, small, held, radius):
    full = cv.resize(area, images[0].shape[1::-1], interpolation=cv.INTER_NEAREST)
    inside = cv.distanceTransform(full.astype("B"), cv.DIST_L2, 5) > radius

    def inspect(i):
        return residual(images[i], inside, centers[i], first[i], radius)

    limit = cutoff([inspect(i)[0] for i in range(held)])
    out = {}
    for i in np.flatnonzero(small[held:]) + held:
        scores, tip = inspect(i)
        if scores[0] > limit and tip is not None and tip.any():
            out[i - held] = tip
    return out


def select(old, whole, opening, broken, tip):
    broad = np.array_equal(old, whole)

    def replace(mask):
        return mask if mask is not None else old

    best = next((x for x in (opening, broken, tip) if x is not None), None)
    return {
        "prior": old,
        "opening": replace(opening),
        "gap": replace(broken),
        "end": replace(tip),
        "narrow": replace(best) if broad else old,
        "combined": replace(best) if broad or not old.any() else old,
    }


def inspect(
    root,
    seed,
    images,
    band,
    measured,
    n,
    nt,
    held,
    area,
    first,
    small,
    prior,
    surface,
    review=None,
):
    shape = images[0].shape[:2]
    whole = cv.resize(area, shape[::-1], interpolation=cv.INTER_NEAREST) > 0
    arcs = compact(measured, band, n, nt, held, seed, shape)
    ends = tips(images, area, measured[0][:, :n], first, small, held, band[0])
    rows = {}
    labels = []
    for i, ((path, color, material), old, (op, gap)) in enumerate(
        zip(surface, prior, arcs, strict=True)
    ):
        label = path.parent.name
        gt = (
            np.zeros(shape, bool)
            if label == "good"
            else load_mask(root, label, path, shape)
        )
        labels.append(label)
        choices = select(old, whole, op, gap, ends.get(i))
        if review is not None:
            obj = choices["combined"]
            previous = color if color.any() else (obj if obj.any() else material)
            for name, mask in review(i + held, previous).items():
                rows.setdefault(name, []).append(joint.m.statistics(mask, gt))
            continue
        for name, obj in choices.items():
            mask = color if color.any() else (obj if obj.any() else material)
            rows.setdefault(name, []).append(joint.m.statistics(mask, gt))
    for group in ("logical", "structural", "combined"):
        ids = [
            i
            for i, l in enumerate(labels)
            if group == "combined" or l in ("good", group + "_anomalies")
        ]
        subset = {key: [stats[i] for i in ids] for key, stats in rows.items()}
        for name, stats in subset.items():
            yield f"{root.name} {name}_{seed} {group} {joint.m.summarize(stats, subset['prior'])}"


def run(roots, seeds=(42, 7), review=None):
    refs, models = joint.train(roots, seeds)
    cache = {}
    results = []

    def receive(root, state, row, vp, data, valid, seed):
        k, n = row[:2]
        details = joint.inventory_details(state, row, vp, data, valid, seed)
        if details is None:
            return
        masks, scan, small, held = details
        nt = len(data[2])
        paths = (
            sorted(root.glob("train/good/*.png"))[:nt]
            + sorted(root.glob("validation/good/*.png"))
            + sorted(root.glob("test/*/*.png"))
        )
        images = [joint.m.read(p) for p in paths]
        size, band = learn_band(images[:nt], state[3][:, :n].numpy(), k)
        if band is None or sum(q for _, q in scan[0]) != 2:
            return
        if root not in cache:
            cache[root] = {s: [] for s in seeds}
            for p, s, a, b in joint.surfaces(root, refs[roots.index(root)], models):
                cache[root][s].append((p, np.packbits(a), np.packbits(b)))
        shape = images[0].shape[:2]

        def restore(bits):
            return joint.unpack((shape, bits), shape)

        surface = ((p, restore(a), restore(b)) for p, a, b in cache[root][seed])
        measured = measure(images, band, n, size)
        first = [r[0][-1] if r else np.zeros_like(state[1]) for r in scan[4]]
        results.extend(
            inspect(
                root,
                seed,
                images,
                band,
                measured,
                n,
                nt,
                held,
                state[1],
                first,
                small,
                masks,
                surface,
                None if review is None else review(images, scan, nt, held, seed),
            )
        )

    yield from joint.family.run(roots, seeds, on_inventory=receive)
    yield from results


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in run(list(map(Path, sys.argv[1:]))):
        print(line, flush=True)
