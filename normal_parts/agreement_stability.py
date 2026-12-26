"""Recount all six-run groups from observed joint patterns of twelve independently fit masks."""

import json
import lzma
import sys
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path

import numpy as np

from localization_metrics import load_mask

from .agreement_inspector import STARTS
from .agreement_weight import analysis
from .substance_results import read, summarize
from .warning_cache import paths, unpack
from .warning_cache import read as image


def collect(root, main, extra, second):
    result = {}
    with ExitStack() as stack:
        streams = [
            stack.enter_context(lzma.open(folder / f"{s + offset}.bin.xz", "rb"))
            for offset in (0, 1000)
            for i, s in enumerate(STARTS)
            for folder in [second if offset else main if i < 2 else extra]
        ]
        for path in paths(root):
            shape = image(path).shape[:2]
            key = path.parent.name + "/" + path.stem
            code = np.zeros(shape, np.int32)
            for i, f in enumerate(streams):
                mask = unpack(f.read((code.size + 7) // 8), shape)
                code += np.int32(mask) << i
            if path.parent.name != "good":
                code += 4096 * np.int32(load_mask(root, path.parent.name, path, shape))
            hist = np.bincount(code.ravel(), minlength=8192).reshape(2, 4096)
            ids = np.flatnonzero(hist.sum(0))
            result[key] = [ids.tolist(), *hist[:, ids].tolist()]
        if any(f.read(1) for f in streams):
            raise ValueError("Unexpected trailing predictions")
    return result


def decisions(item, groups, factors=None):
    ids, negative, positive = np.asarray(item)
    if (
        len(set(ids)) != len(ids)
        or ids.min() < 0
        or ids.max() >= 4096
        or np.any(negative < 0)
        or np.any(positive < 0)
    ):
        raise ValueError("Invalid joint masks")
    bits = ((ids[:, None] >> np.arange(12)) & 1).astype(float)
    areas = positive + negative
    shared = bits.T @ (areas[:, None] * bits)
    size = shared.diagonal()
    union = size[:, None] + size[None, :] - shared
    iou = np.divide(shared, union, out=np.ones_like(union), where=union > 0)
    weights = np.median(iou[groups[:, :, None], groups[:, None, :]], axis=2)
    weights[weights.sum(1) == 0] = 1.0
    if factors is not None:
        weights *= factors[groups]
    score = np.einsum("ijk,jk->ij", bits[:, groups], weights)
    keep = score >= 0.4 * weights.sum(1) - 1e-8
    return keep


def estimate(item, groups, factors=None):
    keep = decisions(item, groups, factors)
    _, negative, positive = np.asarray(item)
    areas = negative + positive
    return np.stack(
        (np.full(len(groups), positive.sum()), positive @ keep, areas @ keep), axis=1
    )


def audit(data, root):
    groups = np.array(list(combinations(range(12), 6)))
    first, second = [
        read(root / f"normal_parts_{name}.json.xz")
        for name in ("detail_votes", "agreement_1000")
    ]
    if not first.keys() == second.keys() == data.keys():
        raise ValueError("Incomplete coverage")
    for k, item in data.items():
        ids, *counts = np.asarray(item)
        for shift, ref in ((0, first), (6, second)):
            for values, expected in zip(counts, ref[k], strict=True):
                if not np.array_equal(
                    np.bincount((ids >> shift) & 63, weights=values, minlength=64),
                    expected,
                ):
                    raise ValueError("Unmatched group histogram")
    rows = {k: estimate(v, groups) for k, v in data.items()}
    for ref, index in ((first, 0), (second, -1)):
        if analysis(ref)["median_0.4"] != {
            k: v[index].tolist() for k, v in rows.items()
        }:
            raise ValueError("Group decisions disagree")
    reports = [
        summarize({k: v[j].tolist() for k, v in rows.items()})
        for j in range(len(groups))
    ]
    for key in ("logical_anomalies", "combined", "structural_anomalies"):
        scores = np.array([r[key]["dice"] for r in reports])
        passed = np.array([r[key]["passed"] for r in reports])
        print(
            key,
            np.percentile(scores, [0, 10, 50, 90, 100]),
            int(passed.sum()),
            int((passed & passed[::-1]).sum() // 2),
        )
    all_rows = {
        k: estimate(v, np.arange(12)[None, :])[0].tolist() for k, v in data.items()
    }
    print("All twelve", summarize(all_rows))
    return reports, all_rows


if __name__ == "__main__":
    path = Path("normal_parts_twelve_votes.json.xz")
    if len(sys.argv) > 1:
        data = collect(*map(Path, sys.argv[1:]))
        with lzma.open(path, "xt") as f:
            json.dump(data, f)
    else:
        data = read(path)
    audit(data, Path("."))
