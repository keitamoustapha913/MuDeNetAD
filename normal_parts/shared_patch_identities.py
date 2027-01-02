"""Measure whether shared features preserve the mix of recurring components."""

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import shared_occurrences as occ
from . import shared_patch_queries as queries
from .shared_part_mix import support
from .shared_pigment_report import recount


def features(batch, net, weight, n):
    scores, xy = queries.rank(batch, net, weight)
    matches = (xy[:, :n, None] == batch[1][:, None]).all(-1)
    if not matches.any(-1).all():
        raise ValueError("Ranked point missing from source")
    indices = matches.int().argmax(2)
    crops = batch[2][torch.arange(len(xy))[:, None], indices]
    return scores, xy, queries.embed(crops, net)


def assign(x, centers):
    distances = torch.cdist(x, centers)
    labels = distances.argmin(2)
    counts = torch.nn.functional.one_hot(labels, len(centers)).sum(1)
    return counts


@dataclass
class Inventory:
    centers: torch.Tensor
    expected: torch.Tensor
    agreements: int

    @classmethod
    def learn(cls, x, seed):
        best = None
        for size in range(2, x.shape[1] + 1):
            cv.setRNGSeed(seed)
            _, _, centers = cv.kmeans(
                x.flatten(0, 1).numpy(),
                size,
                None,
                (cv.TERM_CRITERIA_MAX_ITER, 30, 0),
                10,
                cv.KMEANS_PP_CENTERS,
            )
            centers = torch.from_numpy(centers)
            counts = assign(x, centers)
            mixes, freq = counts.unique(dim=0, return_counts=True)
            expected = mixes[freq.argmax()]
            if (expected == 0).any():
                continue
            hits = int(freq.max())
            if best is None or hits > best.agreements:
                best = cls(centers, expected, hits)
        return best

    def conflicts(self, x):
        counts = assign(x, self.centers)
        return (counts != self.expected).any(1)


def logits(x, centers):
    return 2 * x @ centers.T - centers.square().sum(-1)


def adapt(x, inventory):
    """Refine the nearest-center classifier using the normal counts in each photo."""
    initial = logits(x, inventory.centers)
    scale = initial.std(-1).mean().clamp_min(1e-5)
    w = (2 * inventory.centers.T / scale).requires_grad_()
    b = (-inventory.centers.square().sum(-1) / scale).requires_grad_()
    opt = torch.optim.Adam([w, b], lr=0.01)
    for _ in range(200):
        prob = (x @ w + b).softmax(-1)
        error = (prob.sum(1) - inventory.expected).square().sum(1).mean()
        uncertainty = (prob * (1 - prob)).sum(-1).mean()
        loss = error + 0.5 * uncertainty
        opt.zero_grad()
        loss.backward()
        opt.step()
    return w.detach(), b.detach()


def evidence(scores, expected):
    # A conflict is only as convincing as the least certain identification.
    best = scores.topk(2, -1).values
    counts = torch.nn.functional.one_hot(scores.argmax(-1), len(expected)).sum(1)
    margin = (best[:, :, 0] - best[:, :, 1]).amin(1)
    return torch.where((counts != expected).any(1), margin, 0.0)


def report(row, trained, seed, test, truth, gray):
    k, n, training, valid, _ = row
    _, _, net, weight = trained
    a, pts, x = features(training, net, weight, n)
    _, _, v = features(valid, net, weight, n)
    model = Inventory.learn(x, seed)
    if model is None:
        return "no_inventory"
    matches = int((~model.conflicts(v)).sum())
    counts = ",".join(map(str, model.expected.tolist()))
    shuffled = x.flatten(0, 1)[
        torch.randperm(len(x) * n, generator=torch.Generator().manual_seed(seed))
    ].reshape_as(x)
    shuffle_hits = int((~model.conflicts(shuffled)).sum())
    prefix = f"{counts} {model.agreements} {matches} {shuffle_hits}"
    if model.agreements < 0.8 * len(x) or matches < 0.8 * len(v):
        return prefix + " unstable"
    a = queries.shortage_reference(a, n, True)
    c, xy, z = features(test, net, weight, n)
    conflict = model.conflicts(z)
    control_w, control_b = adapt(shuffled, model)
    control = [evidence(t @ control_w + control_b, model.expected) for t in (v, z)]
    randomized = control[1] > control[0].max()
    w, b = adapt(x, model)
    observations = [evidence(logits(t, model.centers), model.expected) for t in (v, z)]
    adjusted = [evidence(t @ w + b, model.expected) for t in (v, z)]
    calibrated = observations[1] > observations[0].max()
    learned = adjusted[1] > adjusted[0].max()
    prefix += f" {int((control[0] == 0).sum())} {int((adjusted[0] == 0).sum())}"
    region = occ.search_region(pts, n, k)
    area = support(gray, pts[:, :n])
    if area is None:
        area = region
    rows = [[] for _ in range(7)]
    for i, (label, gt) in enumerate(truth):
        prior = occ.outline(a, pts, n, k, c[i], xy[i], gt.shape)

        missing = c[i, n - 1] < a[:, n - 1].min()
        masks = [prior] * 7
        if not prior.any():
            hull = cv.resize(region, gt.shape[::-1], interpolation=cv.INTER_NEAREST) > 0
            flags = (
                conflict[i],
                calibrated[i],
                randomized[i],
                adjusted[1][i] > 0,
                learned[i],
            )
            masks[1:6] = [hull if active else prior for active in flags]
        if missing or (not prior.any() and learned[i]):
            masks[-1] = (
                cv.resize(area, gt.shape[::-1], interpolation=cv.INTER_NEAREST) > 0
            )
        for group, mask in zip(rows, masks, strict=True):
            group.append((label, gt.sum(), (mask & gt).sum(), mask.sum()))

    def summarize(group):
        mean = np.mean(
            [
                200 * h / (a + p)
                for label, a, h, p in group
                if label == "logical_anomalies"
            ]
        )
        return f"{recount(group)} {mean:.3f}"

    return prefix + " " + " ".join(map(summarize, rows))


def run(roots, seeds=(42, 7)):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Expected five different collections")
    rows = [queries.prepare(root) for root in roots]
    tests = {}
    for seed in seeds:
        for i, prefix, trained in queries.compare(rows, [seed]):
            result = "inactive"
            if trained is not None:
                if i not in tests:
                    gray = occ.gray(sorted(roots[i].glob("train/good/*.png"))[:96])
                    tests[i] = (*queries.inspect(roots[i], rows[i]), gray)
                result = report(rows[i], trained, seed, *tests[i])
            yield f"{roots[i].name} {prefix} {result}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in run(list(map(Path, sys.argv[1:]))):
        print(line, flush=True)
