"""Reproduce regional and object predictions and compare priorities on all five products."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_count_route import describe_rows, inventories, route
from .shared_patch_tally import learn
from .shared_regional_tally import inspect, outlines
from .shared_regional_tally_report import earlier
from .shared_site_exchange import describe
from .shared_tally_gate import gate, scale_maps
from .shared_witness_audit import dataset


def evaluate(root, data, parts, source=earlier):
    t, v, q, actual, area, labels = data
    fit = t[:-128]
    center = fit.mean((0, 2), keepdim=True)
    scale = fit.std((0, 2), keepdim=True).clamp_min(3)
    train = describe((fit - center) / scale)
    batch = describe((torch.cat([t[-128:], v, q]) - center) / scale)
    n = len(v)
    archive = Path("shared_regional_tally_results.txt").read_text().splitlines()
    for seed, raw in source(data):
        prefix = f"{root.name} net{seed}"
        x = scale_maps(raw, 32)[32:]
        prior = gate(x, x.flatten(1).amax(1), n)[2]
        _, net = learn(train, seed)
        with torch.no_grad():
            ref, query = net(batch).split([64, len(batch) - 64])
        score, regions = inspect(ref, query, "independent")
        _, proposals = outlines(score, regions, ref, query[64:], n)
        mask = torch.where(
            prior.flatten(1).any(1)[:, None, None], prior, proposals["material"][2]
        ).numpy()
        regional = list(
            zip(
                labels,
                actual.sum((1, 2)),
                (mask * actual).sum((1, 2)),
                (mask * area).sum((1, 2)),
            )
        )
        group = parts.get((root.name, seed))
        lines = list(describe_rows(prefix, route(regional, group)))
        check = (
            lines[0]
            .replace(" regional ", " learned_independent_material_fallback ")
            .rsplit(" ", 1)[0]
            + " "
        )
        if not any(row.startswith(check) for row in archive):
            raise ValueError(f"Archived baseline changed: {check}")
        print(prefix, "active", int(group is not None), flush=True)
        print(*lines, sep="\n", flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    parts = inventories(roots)
    for root in roots:
        evaluate(root, dataset(root), parts)
