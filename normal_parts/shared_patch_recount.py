"""Recheck compact shortages using partially obscured healthy examples."""

import sys
from pathlib import Path

import cv2 as cv
import torch
from torch.nn import functional as F

from . import shared_dense_recount as rec
from . import shared_patch_anchor as anchor
from . import shared_patch_center as center
from . import shared_patch_family as family


def normalize(x, k):
    def avg(t):
        return F.avg_pool2d(t, k, 1, k // 2, count_include_pad=False)

    m = avg(x)
    return (x - m) / (avg(x * x) - m * m).clamp_min(0.0004).sqrt()


def supported(scores, centers, proposals, nv, n, k):
    """Check the last expected peak against healthy surplus and proposal proximity."""
    limit = scores[:nv, n].max()
    confident = scores[nv:, n - 1] > limit
    delta = centers[nv:, n - 1, None] - proposals
    near = delta.float().norm(dim=-1).amin(1) <= k / 4
    return confident, confident & near


def window(area, point, k, shape):
    y, x = point
    r = k // 2
    region = area.copy()
    region.fill(0)
    region[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1] = 1
    return (
        cv.resize(region.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST) > 0
    )


def evaluate(state, row, valid_pts, data, valid, seed):
    scan, mass, nt, held = family.prepare(state, row, valid_pts, data, valid)
    if scan is None or mass is None:
        yield "no_family"
        return
    k, n = row[:2]
    _, area, a, _, c, _, _ = state
    _, _, train, truth, test = data
    prob = family.classify(*family.descriptors(scan), scan[0], nt, seed, True)
    total = mass + anchor.remaining(scan, area, nt)
    small = total < total[:held].min()
    prior = list(center.predictions(state, n, k, [g.shape for _, g in truth]))

    def score(masks):
        return anchor.compare(scan, prob, mass, masks, truth, area, held, [small])[1]

    yield f"baseline 0 {score(prior)}"
    ids = torch.where(c[:, n - 1] < a[:, n - 1].min())[0]
    if not len(ids):
        return
    for aug in (False, True):
        for method, count, masks in recheck(
            state, prior, train, valid, test, n, k, seed, aug
        ):
            name = "obscured" if aug else "intact"
            yield f"{name}_{method} {count} {score(masks)}"


def recheck(state, prior, train, valid, test, n, k, seed, aug):
    _, area, a, pts, c, xy, _ = state
    ids = torch.where(c[:, n - 1] < a[:, n - 1].min())[0]
    if not len(ids):
        for method in ("alone", "agreement"):
            yield method, 0, prior
        return
    x = normalize(train, k)
    query = normalize(torch.cat([valid, test[ids]]), k)
    # The reused fitter doubles its input coordinates for a finer grid.
    net = rec.fit(x, pts / 2, k, n, seed, aug)
    scores, centers = rec.scan(net, query, area, k)
    choices = supported(scores, centers, xy[ids], len(valid), n, k)
    for method, keep in zip(("alone", "agreement"), choices, strict=True):
        masks = prior.copy()
        for j in torch.where(keep)[0].tolist():
            i = int(ids[j])
            point = centers[len(valid) + j, n - 1].tolist()
            masks[i] = (window(area, point, k, prior[i][0].shape), False)
        yield method, int(keep.sum()), masks


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in family.run(list(map(Path, sys.argv[1:])), evaluator=evaluate):
        print(line, flush=True)
