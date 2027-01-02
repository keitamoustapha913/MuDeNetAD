"""Segment damaged regions within the learned item windows."""

import sys
from functools import partial
from pathlib import Path

import cv2 as cv
import torch
from torch import nn
from torch.nn import functional as F

from .shared_dense_corruption import study
from .shared_dense_mobile_report import evaluate
from .shared_dense_slots import load_collections


@torch.random.fork_rng(devices=[])
def segment(crops, n, seed, nt, steps=500):
    torch.manual_seed(seed)
    x = torch.as_tensor(crops).float() / 255
    x = (x - x.mean((-1, -2), keepdim=True)) / x.std((-1, -2), keepdim=True).clamp_min(
        0.04
    )
    net = nn.Sequential(
        nn.Conv2d(1, 12, 5, padding=2),
        nn.SiLU(),
        nn.Conv2d(12, 16, 5, stride=2, padding=2),
        nn.SiLU(),
        nn.Conv2d(16, 16, 5, padding=2),
        nn.SiLU(),
        nn.Conv2d(16, 12, 5, padding=2),
        nn.SiLU(),
        nn.Conv2d(12, 1, 1),
        nn.Upsample(scale_factor=2, mode="bilinear"),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    y, u = torch.meshgrid(torch.arange(24), torch.arange(24), indexing="ij")
    for j in range(steps):
        pos = x[torch.randint(nt, (40,)), torch.randint(n, (40,))]
        neg = x[torch.randint(nt, (40,)), torch.randint(n, n + 2, (40,))]

        def center():
            return torch.randint(4, 20, (40, 1, 1))

        mask = (u - center()).square() + (y - center()).square() < torch.randint(
            3, 10, (40, 1, 1)
        ).square()
        mask[:8] = False
        mixed = torch.where(mask, neg, pos)
        score = net(mixed.rot90(j % 4, (-1, -2))[:, None])[:, 0].rot90(-j % 4, (-1, -2))
        loss = F.binary_cross_entropy_with_logits(
            score, mask.float(), pos_weight=torch.tensor(3.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return (
            sum(
                net(x[:, :n].flatten(0, 1).rot90(j, (-1, -2))[:, None])
                .rot90(-j, (-1, -2))
                .reshape(len(x), n, 24, 24)
                for j in range(4)
            )
            / 4
        )


def shrink(box, heat, threshold):
    x, y, w, h = cv.boundingRect(box.astype("B"))
    if w == 0:
        return box
    result = box.copy()
    result[y : y + h, x : x + w] &= cv.resize(heat, (w, h)) > threshold
    return result if result.any() else box


def refine(crops, n, seed, nt, held, selected, prior, scores):
    heat = segment(crops, n, seed, nt).numpy()
    for name, threshold in [("positive", 0.0), ("relaxed", -2.0)]:
        out = selected.copy()
        for i in selected.keys() - prior.keys():
            j = int(scores[held + i].argmax())
            out[i] = shrink(out[i], heat[held + i, j], threshold)
        yield name, threshold, out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    roots = list(map(Path, sys.argv[2:]))
    cols = load_collections(roots)
    for root, train_grid in zip(roots, cols, strict=True):
        extra = sorted(root.glob("train/good/*.png"))[len(train_grid) :]
        for line in evaluate(
            root,
            cols,
            train_grid,
            partial(study, extra=extra, refine=refine),
            seeds=(seed,),
        ):
            print(line, flush=True)
