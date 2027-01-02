"""Learn patch similarity from many healthy crops, then rank recurring matches."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from localization_metrics import load_mask

from . import shared_occurrences as occ
from .data import read
from .shared_patch_counter import resize
from .shared_pigment_report import recount


def candidates(images, pattern):
    k = pattern.shape[-1]
    strength, centers = occ.raw(images, pattern)
    crops = occ.crop(images, centers, k)
    patches = resize(crops.flatten(0, 1)[:, None]).reshape(*centers.shape[:2], 11, 11)
    return strength, centers, patches


def prepare(root):
    paths = sorted(root.glob("train/good/*.png"))[:96]
    if len(paths) != 96:
        raise ValueError("Need 96 healthy training photos")
    x = occ.gray(paths)
    _, pattern, n = occ.discover(x)
    valid = occ.gray(sorted(root.glob("validation/good/*.png")))
    return (
        pattern.shape[-1],
        n,
        candidates(x, pattern),
        candidates(valid, pattern),
        pattern,
    )


def normalize(patches):
    x = patches.flatten(-2)
    centered = x - x.mean(-1, keepdim=True)
    return centered / (centered.square().mean(-1, keepdim=True) + 0.0025).sqrt()


@torch.random.fork_rng(devices=[])
def train(groups, seed, steps=250):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(121, 96), nn.SiLU(), nn.Linear(96, 48))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    pool = torch.cat([g.flatten(0, 1) for g in groups])
    for step in range(steps):
        x = pool[torch.randint(len(pool), (96,))]
        y = x.rot90(step % 4, (-1, -2)) + 0.025 * torch.randn_like(x)
        a, b = F.normalize(net(normalize(torch.cat([x, y]))), dim=-1).chunk(2)
        logits = a @ b.T / 0.08
        loss = F.cross_entropy(logits, torch.arange(len(x)))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def embed(x, net):
    views = torch.stack([normalize(x.rot90(j, (-1, -2))) for j in range(4)])
    if net is not None:
        views = net(views)
    return views.mean(0)


def fit(x, n):
    # Give the two provisional classes equal total weight.
    pos, neg = x[:, :n].flatten(0, 1), x[:, n:].flatten(0, 1)
    delta = pos.mean(0) - neg.mean(0)
    cov = 0
    for group in (pos, neg):
        diff = group - group.mean(0)
        cov = cov + diff.T @ diff / len(group)
    ridge = torch.eye(len(delta)) * (cov.diagonal().mean() * 0.1 + 1e-6)
    return torch.linalg.solve(cov + ridge, delta)


def rank(batch, net, weight):
    values, points, crops = batch
    if weight is None:
        return values, points
    scores = embed(crops, net) @ weight
    scores = scores.masked_fill(values < -1, -1e3)
    v, order = scores.sort(dim=1, descending=True)
    return v, torch.gather(points, 1, order[:, :, None].expand_as(points))


def compare(rows, seeds):
    groups = [row[2][2] for row in rows]
    for seed in seeds:
        shared = train(groups, seed)
        random = train(groups, seed, 0)
        for i, (_, n, training, valid, _) in enumerate(rows):
            excluded = train(groups[:i] + groups[i + 1 :], seed)
            for name, net in [
                ("template", None),
                ("pixels", None),
                ("random", random),
                ("shared", shared),
                ("excluded", excluded),
            ]:
                weight = None if name == "template" else fit(embed(training[2], net), n)
                a, pts = rank(training, net, weight)
                b, _ = rank(valid, net, weight)
                threshold = occ.count(a, n)
                counts = [int(((s > threshold).sum(1) == n).sum()) for s in (a, b)]
                prefix = f"{seed} {name} {n} {counts[0]} {counts[1]}"
                yield i, prefix, (a, pts, net, weight) if occ.stable(a, b, n) else None


def inspect(root, row):
    paths = sorted(root.glob("test/*/*.png"))
    test = candidates(occ.gray(paths), row[-1])
    truth = []
    for p in paths:
        label = p.parent.name
        shape = read(p).shape[:2]
        gt = (
            load_mask(root, label, p, shape)
            if label != "good"
            else np.zeros(shape, bool)
        )
        truth.append((label, gt))
    return test, truth


def shortage_reference(a, n, trim):
    """Leave surplus limits intact while testing one unusually weak healthy match."""
    if not trim:
        return a
    ref = a.clone()
    ref[:, n - 1] = a[:, n - 1].clamp_min(a[:, n - 1].kthvalue(2).values)
    return ref


def score(row, trained, test, truth, trim=False):
    k, n = row[:2]
    a, pts, net, weight = trained
    c, xy = rank(test, net, weight)
    a = shortage_reference(a, n, trim)
    results = []
    for (label, gt), s, centers in zip(truth, c, xy, strict=True):
        mask = occ.outline(a, pts, n, k, s, centers, gt.shape)
        results.append((label, gt.sum(), (mask & gt).sum(), mask.sum()))
    return recount(results)


def run(roots, seeds=(42, 7)):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Expected five different collections")
    rows = [prepare(root) for root in roots]
    tests = {}
    for i, prefix, trained in compare(rows, seeds):
        result = "inactive"
        if trained is not None:
            if i not in tests:
                tests[i] = inspect(roots[i], rows[i])
            result = " ".join(
                score(rows[i], trained, *tests[i], trim=trim) for trim in (False, True)
            )
        yield f"{roots[i].name} {prefix} {result}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in run(list(map(Path, sys.argv[1:]))):
        print(line, flush=True)
