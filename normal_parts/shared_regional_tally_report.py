"""Run independent composition decisions and measure recovery on previously silent photos."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_patch_heads_report import predictions
from .shared_patch_tally import learn
from .shared_regional_tally import inspect, outlines
from .shared_site_exchange import describe
from .shared_tally_gate import gate, ranking, scale_maps
from .shared_witness_audit import dataset, results


def earlier(data):
    for seed, tests, *_ in predictions(*data[:3]):
        yield seed, tests["stronger"]


def recovery(mask, silent, actual, labels):
    signal = mask.numpy()
    extra = signal.any((1, 2)) & silent
    logical = labels == "logical_anomalies"
    covered = (actual * signal).sum((1, 2))
    pool = logical & silent
    return [
        int(pool.sum()),
        int((pool & extra).sum()),
        int((pool & (covered > 0)).sum()),
        int(actual[pool].sum()),
        int(covered[pool].sum()),
        int((extra & (labels == "good")).sum()),
    ]


def evaluate(root, data, source=earlier):
    t, v, q, actual, area, labels = data
    fit = t[:-128]
    center = fit.mean((0, 2), keepdim=True)
    scale = fit.std((0, 2), keepdim=True).clamp_min(3)
    train = describe((fit - center) / scale)
    batch = describe((torch.cat([t[-128:], v, q]) - center) / scale)
    n = len(v)
    archive = Path("shared_patch_heads_results.txt").read_text().splitlines()
    for seed, raw in source(data):
        prefix = f"{root.name} net{seed}"
        x = scale_maps(raw, 32)[32:]
        prior = gate(x, x.flatten(1).amax(1), n)
        silent = ~prior[2].flatten(1).any(1)
        values = {"stronger": prior}
        for tag, net in zip(("initial", "learned"), learn(train, seed)):
            with torch.no_grad():
                ref, query = net(batch).split([64, len(batch) - 64])
            for mode in ("global", "independent", "shared"):
                score, regions = inspect(ref, query, mode)
                _, proposals = outlines(score, regions, ref, query[64:], n)
                for key, result in proposals.items():
                    name = f"{tag}_{mode}_{key}"
                    values[name] = result
                    print(
                        prefix,
                        name,
                        "recovery",
                        *recovery(result[2], silent.numpy(), actual, labels),
                        flush=True,
                    )
                    print(
                        prefix,
                        name,
                        "rank",
                        *ranking(score[n:], result[1], labels, actual),
                        flush=True,
                    )
                    if tag == "learned":
                        values[name + "_fallback"] = tuple(
                            torch.where(silent[:, None, None], b, a)
                            for a, b in zip(prior, result)
                        )
        lines = results(prefix, values, actual, area, labels)
        for line in lines:
            if " stronger " in line and line not in archive:
                raise ValueError(f"Archived baseline changed: {line}")
        print(*lines, sep="\n", flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        evaluate(root, dataset(root))
