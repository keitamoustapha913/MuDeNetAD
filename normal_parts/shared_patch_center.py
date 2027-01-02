"""Refine recurring patch centers without supplying component positions."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from . import shared_occurrences as occ
from . import shared_patch_queries as q
from .shared_part_mix import support
from .shared_patch_counter import resize
from .shared_patch_identities import Inventory, adapt, evidence
from .shared_pigment_report import recount


def refine(images, points, pattern):
    """Measure template agreement at quarter-cell steps around each peak."""
    k = pattern.shape[-1]
    # At zero offset the k cells cover exactly the original k by k footprint.
    windows = F.avg_pool2d(F.pad(images, (2, 2, 2, 2), mode="replicate"), 4, 1)[:, 0]
    start = 4 * (points - k // 2)
    offsets = torch.arange(5)[:, None] + 4 * torch.arange(k)[None, :]
    y = start[..., 0, None, None] + offsets
    x = start[..., 1, None, None] + offsets
    patches = windows[
        torch.arange(len(images))[:, None, None, None, None, None],
        y[:, :, :, None, :, None],
        x[:, :, None, :, None, :],
    ]
    patches = patches.flatten(2, 3)
    centered = patches - patches.mean((-1, -2), keepdim=True)
    score = (
        (centered * pattern[0, 0]).sum((-1, -2))
        / (centered.square().mean((-1, -2)) + 0.0025).sqrt()
        / k
    )
    best, idx = score.max(2)
    selected = patches[
        torch.arange(len(images))[:, None], torch.arange(points.shape[1]), idx
    ]

    def scale(p):
        return resize(p.flatten(0, 1)[:, None]).reshape(*points.shape[:2], 11, 11)

    return scale(patches[:, :, 12]), scale(selected), best


def collect(paths, batch, pattern):
    results = []
    for i in range(0, len(paths), 12):
        images = occ.gray(paths[i : i + 12], 4)
        results.append(refine(images, batch[1][i : i + 12], pattern))
    return tuple(torch.cat(series) for series in zip(*results, strict=True))


def load(root, row, *, annotated=True):
    paths_test = sorted(root.glob("test/*/*.png"))
    if annotated:
        test, targets = q.inspect(root, row)
    else:
        test = q.candidates(occ.gray(paths_test), row[-1])
        targets = [q.read(path).shape[:2] for path in paths_test]
    train = sorted(root.glob("train/good/*.png"))[:96]
    paths = [
        train,
        sorted(root.glob("validation/good/*.png")),
        paths_test,
    ]
    batches = [row[2], row[3], test]
    samples = [collect(p, b, row[-1]) for p, b in zip(paths, batches, strict=True)]
    return batches, samples, occ.gray(train), targets, occ.gray(paths[-1])


def ordered(batch, crops, net, weight, n):
    scores, xy = q.rank(batch, net, weight)
    indices = (xy[:, :n, None] == batch[1][:, None]).all(-1).int().argmax(2)
    return scores, xy, q.embed(crops[torch.arange(len(xy))[:, None], indices], net)


def vacant(train, test, area, k):
    """Estimate occupied regions using either direction of brightness change."""
    reference = train[:, 0].median(dim=0).values
    differences = (train[:, 0] - reference).abs()[:, torch.from_numpy(area > 0)]
    cut = cv.threshold((differences.numpy() * 255).astype("B"), 0, 1, cv.THRESH_OTSU)[0]
    width = 2 * (k // 6) + 1
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (width, width))
    free = []
    for frame in (test[:, 0] - reference).abs().numpy() * 255:
        changed = ((frame > cut) & (area > 0)).astype("B")
        closed = cv.morphologyEx(changed, cv.MORPH_CLOSE, kernel)
        contours = cv.findContours(closed, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
        occupied = cv.drawContours(np.zeros_like(area), contours, -1, 1, -1)
        remaining = area * (1 - occupied)
        free.append(remaining if remaining.any() else area)
    return free


def summarize(rows):
    avg = np.mean(
        [200 * h / (a + p) for label, a, h, p in rows if label == "logical_anomalies"]
    )
    return f"{recount(rows)} {avg:.3f}"


def inventory(row, trained, seed, data, method):
    k, n = row[:2]
    batches, samples, gray, _truth, _test_gray = data
    _, _, net, weight = trained
    crops = [
        b[2] if method == "original" else s[0 if method == "fixed" else 1]
        for b, s in zip(batches, samples, strict=True)
    ]
    if method == "rerank":
        batches = [(s[2], b[1], s[1]) for b, s in zip(batches, samples, strict=True)]
        if weight is not None:
            weight = q.fit(q.embed(crops[0], net), n)
        else:
            batches = [sort_template(b) for b in batches]
            crops = [b[2] for b in batches]
    (a, pts, x), (b, _, v), (c, xy, z) = [
        ordered(batch, p, net, weight, n)
        for batch, p in zip(batches, crops, strict=True)
    ]
    if not occ.stable(a, b, n):
        return "unstable_count"
    model = Inventory.learn(x, seed)
    if model is None:
        return "no_inventory"
    matches = int((~model.conflicts(v)).sum())
    counts = ",".join(map(str, model.expected.tolist()))
    prefix = f"{counts} {model.agreements} {matches}"
    if model.agreements < 0.8 * len(x) or matches < 0.8 * len(v):
        return prefix + " unstable_mix"
    w, bias = adapt(x, model)
    val = evidence(v @ w + bias, model.expected)
    violations = evidence(z @ w + bias, model.expected) > val.max()
    a = q.shortage_reference(a, n, True)
    area = support(gray, pts[:, :n])
    if area is None:
        area = occ.search_region(pts, n, k)
    return f"{prefix} {int((val == 0).sum())}", area, a, pts, c, xy, violations


def predictions(state, n, k, shapes):
    _, area, a, pts, c, xy, violations = state
    for i, shape in enumerate(shapes):
        mask = occ.outline(a, pts, n, k, c[i], xy[i], shape)
        large = c[i, n - 1] < a[:, n - 1].min() or (not mask.any() and violations[i])
        if large:
            mask = cv.resize(area, shape[::-1], interpolation=cv.INTER_NEAREST) > 0
        yield mask, large


def evaluate(row, trained, seed, data, method):
    state = inventory(row, trained, seed, data, method)
    if isinstance(state, str):
        return state
    prefix, area = state[:2]
    k, n = row[:2]
    _, _, gray, truth, test_gray = data
    rows = []
    trimmed = []
    free = vacant(gray, test_gray, area, k)
    masks = predictions(state, n, k, [gt.shape for _, gt in truth])
    for i, ((label, gt), (mask, large)) in enumerate(zip(truth, masks, strict=True)):
        rows.append((label, gt.sum(), (mask & gt).sum(), mask.sum()))
        if large:
            mask = (
                cv.resize(free[i], gt.shape[::-1], interpolation=cv.INTER_NEAREST) > 0
            )
        trimmed.append((label, gt.sum(), (mask & gt).sum(), mask.sum()))
    return f"{prefix} {summarize(rows)} {summarize(trimmed)}"


def sort_template(batch):
    scores, points, crops = batch
    values, order = scores.sort(dim=1, descending=True)
    ids = torch.arange(len(order))[:, None]
    return values, points[ids, order], crops[ids, order]


def run(roots, seeds=(42, 7)):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Expected five different collections")
    rows = [q.prepare(root) for root in roots]
    tests = {}
    for seed in seeds:
        for i, prefix, trained in q.compare(rows, [seed]):
            title = f"{roots[i].name} {prefix}"
            if trained is None:
                yield title + " inactive"
                continue
            if i not in tests:
                tests[i] = load(roots[i], rows[i])
            for method in ("original", "fixed", "refined", "rerank"):
                yield f"{title} {method} " + evaluate(
                    rows[i], trained, seed, tests[i], method
                )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in run(list(map(Path, sys.argv[1:]))):
        print(line, flush=True)
