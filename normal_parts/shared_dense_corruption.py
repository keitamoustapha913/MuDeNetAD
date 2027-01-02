"""Recognize damaged inventory items using artificial holes in healthy crops."""

import sys
from functools import partial
from pathlib import Path

import cv2 as cv
import torch
from torch import nn
from torch.nn import functional as F

from .shared_dense_mobile_report import evaluate
from .shared_dense_recount import window
from .shared_dense_repair import repair
from .shared_dense_slots import load_collections
from .shared_part_mix import patches


@torch.random.fork_rng(devices=[])
def detect(crops, n, seed, nt, steps=400):
    """Only sample the training prefix when fitting. Score all crops after fitting."""
    torch.manual_seed(seed)
    x = torch.as_tensor(crops).float() / 255
    x = (x - x.mean((-1, -2), keepdim=True)) / x.std((-1, -2), keepdim=True).clamp_min(
        0.04
    )
    net = nn.Sequential(
        nn.Conv2d(1, 12, 5, stride=2),
        nn.SiLU(),
        nn.Conv2d(12, 24, 3, stride=2),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(384, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    y, u = torch.meshgrid(torch.arange(24), torch.arange(24), indexing="ij")
    for j in range(steps):
        pos = x[torch.randint(nt, (64,)), torch.randint(n, (64,))]
        neg = x[torch.randint(nt, (64,)), torch.randint(n, n + 2, (64,))]

        def center():
            return torch.randint(4, 20, (64, 1, 1))

        mask = (u - center()).square() + (y - center()).square() < torch.randint(
            3, 10, (64, 1, 1)
        ).square()
        mixed = torch.where(mask, neg, pos)
        a, b = net(torch.cat([mixed, pos]).rot90(j % 4, (-1, -2))[:, None]).chunk(2)
        loss = (F.softplus(-a) + F.softplus(b)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        s = (
            sum(
                net(x.flatten(0, 1).rot90(j, (-1, -2))[:, None]).reshape(len(x), -1)
                for j in range(4)
            )
            / 4
        )
    return s[:, :n]


def review(
    pred,
    types,
    confidence,
    scores,
    nt,
    held,
    xy,
    width,
    shape,
    prior,
    require_uncertain,
):
    """Protect existing corrections, shortages and extras from local substitutions."""
    fit_limit = scores[:nt].max().clamp_min(0)
    limit = scores[:held].max().clamp_min(0)
    n = types.shape[-1]
    result = prior.copy()
    for i, kind in enumerate(pred.tolist()):
        if i in prior or kind not in (0, 3):
            continue
        uncertain = types[i, :n].amax(1).min() < confidence
        if require_uncertain and kind == 3 and not uncertain:
            continue
        cut = fit_limit if require_uncertain and kind == 3 else limit
        peak, j = scores[held + i].max(0)
        if peak > cut:
            result[i] = window(shape, (xy[i, j] * 2).long().tolist(), width)
    return result


def study(
    images,
    healthy,
    points,
    nt,
    k,
    n,
    seed,
    area,
    raw,
    xy,
    probs,
    confidence,
    *,
    extra,
    refine=None,
):
    prior = next(
        (
            local
            for name, _, local in repair(
                images,
                healthy,
                points,
                nt,
                k,
                n,
                seed,
                area,
                raw,
                xy,
                probs,
                confidence,
                extra=extra,
            )
            if name == "obscured_complete"
        ),
        None,
    )
    if prior is None:
        return
    held = len(healthy)
    crops = patches(healthy + images, torch.cat([points, xy])[:, : n + 2].numpy(), k)
    runs = [detect(crops, n, seed + j, nt) for j in range(3)]
    for name, scores in [("single", runs[0]), ("average", torch.stack(runs).mean(0))]:
        for guard in [False, True]:
            result = review(
                raw,
                probs,
                confidence,
                scores,
                nt,
                held,
                xy,
                2 * k - 1,
                area.shape,
                prior,
                guard,
            )
            yield name + ("_guard" if guard else ""), float(scores[:held].max()), result

            if refine is not None and name == "average" and guard:
                yield from refine(crops, n, seed, nt, held, result, prior, scores)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    cols = load_collections(roots)
    for root, train_grid in zip(roots, cols, strict=True):
        extra = sorted(root.glob("train/good/*.png"))[len(train_grid) :]
        for line in evaluate(root, cols, train_grid, partial(study, extra=extra)):
            print(line, flush=True)
