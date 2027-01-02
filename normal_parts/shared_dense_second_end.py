"""Reconsider uncertain head detections by leaving one predicted shaft visible."""

import lzma
import sys
from functools import partial
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_dense_unexplained as edge
from .shared_dense_archive import write_masks
from .shared_dense_unexplained_report import evaluate


def sample(gray, mask, radius):
    """Look inward from both ends of a component, keeping the scale relative to the detector."""
    y, x = np.where(mask)
    xy = np.c_[x, y]
    center = xy.mean(0)
    axis = np.linalg.eigh(np.cov(xy.T))[1][:, -1]
    normal = np.array([-axis[1], axis[0]])
    pos = (xy - center) @ axis
    span = np.ptp(pos)
    center = center + axis * (pos.min() + pos.max()) / 2
    u, v = np.meshgrid(np.arange(-28, 44), np.arange(-28, 29))
    offsets = np.stack(
        [span / 2 - u * (radius / 14), v * (radius / 14)], -1
    ) @ np.stack([axis, normal])
    grid = np.stack([center + offsets, center - offsets])
    crops = cv.remap(
        gray, grid.reshape(-1, len(u[0]), 2).astype("f"), None, cv.INTER_LINEAR
    ).reshape(grid.shape[:-1])
    return crops, span


@torch.random.fork_rng(devices=[])
def classify(fields, valid, nt, seed, steps=160):
    """Use the brighter end of each healthy example as a provisional head label."""
    torch.manual_seed(seed)
    x = torch.tensor(fields, dtype=torch.float).flatten(0, 1)[:, None] / 128 - 1
    x = nn.functional.avg_pool2d(x, 3).reshape(len(fields), 2, 19, 24)
    bright = x[:, :, 4:15, 10:19].mean((2, 3))
    ids = np.flatnonzero(valid[:nt])
    if not len(ids):
        raise ValueError("No healthy component ends")
    y = bright[ids].argmax(1)
    net = nn.Sequential(
        nn.Conv2d(1, 8, 3),
        nn.SiLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(8, 12, 3),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(12 * 6 * 9, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for j in range(steps):
        ix = torch.randint(len(ids), (32,))
        inp = x[ids[ix]].flatten(0, 1)[:, None]
        if j % 2:
            inp = inp.flip(2)
        logits = net(inp).view(-1, 2)
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, nn.functional.one_hot(y[ix], 2).float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net(x.flatten(0, 1)[:, None]).view(-1, 2).detach().numpy()


def proposals(images, area, compact, rows, angles, lengths, radius):
    inside = cv.distanceTransform(area.astype("B"), cv.DIST_L2, 5) > 2 * radius
    kernel = np.ones((2 * (radius // 4) + 1,) * 2, "B")
    fields = np.zeros((len(images), 2, 57, 72), "B")
    spans = np.zeros(len(images))
    candidates = {}
    for i, (gray, pts, row, theta, widths) in enumerate(
        zip(images, compact, rows, angles, lengths, strict=True)
    ):
        if not np.isfinite(row).all():
            continue
        mask = edge.residual(
            gray, inside, pts, row[:1, 3:5] * 2, theta[:1], widths[:1], radius
        )
        _, labels, ids = edge.clusters(mask, kernel)
        if not len(ids):
            continue
        cluster = (labels == ids[0]) & mask
        if cluster.sum() < max(2, round(radius**2 / 4)):
            continue
        fields[i], spans[i] = sample(gray, cluster, radius)
        if spans[i] < 4 * radius:
            continue
        filled = cv.morphologyEx(cluster.astype("B"), cv.MORPH_CLOSE, kernel) > 0
        target = edge.terminal(cluster, filled, radius)
        if target is not None and target.any():
            candidates[i] = (target, int((target & filled).sum()))
    return fields, spans, candidates


def decide(confidence, logits, candidates, held, prior):
    """Separate projections beyond the shaft from oversized visible ends."""
    low = np.quantile(confidence[:held], 0.1)
    minimum = confidence[:held].min()
    typical = [
        n
        for i, (m, n) in candidates.items()
        if i < held and confidence[i] < low and 2 * n >= m.sum()
    ]
    weak_limit = max(typical, default=np.inf)
    ceiling = max(
        (n for i, (m, n) in candidates.items() if i < held and 2 * n >= m.sum()),
        default=np.inf,
    )
    outputs = {
        k: list(prior) for k in ("geometry", "missing", "weak_only", "large", "joint")
    }
    for i, (target, n) in candidates.items():
        if i < held or confidence[i] >= low:
            continue
        j = i - held
        if prior[j].any() and confidence[i] >= minimum:
            continue
        if 2 * n < target.sum():
            outputs["geometry"][j] = target
            if logits[i].max() < 0:
                outputs["missing"][j] = outputs["joint"][j] = target
        elif not prior[j].any():
            if n > weak_limit:
                outputs["weak_only"][j] = target
            if n > ceiling:
                outputs["large"][j] = outputs["joint"][j] = target
    return outputs


def review(images, area, compact, rows, angles, lengths, radius, nt, held, prior, seed):
    fields, spans, candidates = proposals(
        images, area, compact, rows, angles, lengths, radius
    )
    logits = classify(fields, spans > 0, nt, seed)
    return decide(rows[:, 1, 0], logits, candidates, held, prior)


def export(*args, root, save_to):
    seed = args[-1]
    outputs = review(*args)
    with lzma.open(save_to / f"shared_dense_second_end_{seed}.txt.xz", "xt") as stream:
        write_masks(root, seed, outputs["joint"], stream)
    return outputs


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    args = sys.argv[2:]
    extension = review
    if args[:1] == ["--save-to"]:
        extension = partial(export, root=Path(sys.argv[1]), save_to=Path(args[1]))
        args = args[2:]
    archives = [
        (int(seed), path) for seed, path in zip(args[::2], args[1::2], strict=True)
    ]
    for line in evaluate(Path(sys.argv[1]), archives, extension=extension):
        print(line, flush=True)
