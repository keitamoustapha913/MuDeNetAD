"""Recount a texture branch separately from the ensemble of complete inspectors."""

import json
import lzma
import sys
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path

import numpy as np

from localization_metrics import load_mask

from .agreement_stability import decisions, estimate
from .branch_vote import combine
from .data import read as image
from .independent_results import SEEDS, brief, joint
from .substance_results import read, summarize
from .warning_cache import paths, score, unpack


def histogram(masks, proposals, truth):
    code = sum(np.int32(m) << i for i, m in enumerate([*masks, *proposals]))
    ids, inv = np.unique(code.ravel(), return_inverse=True)
    neg, pos = np.bincount(
        inv.ravel() + len(ids) * truth.ravel().astype(int), minlength=2 * len(ids)
    ).reshape(2, -1)
    return [ids.tolist(), neg.tolist(), pos.tolist()]


def branch_decisions(item, record, groups, required):
    ids, neg, pos = np.asarray(record)
    if ids.min() < 0 or ids.max() >= 1 << 24 or (neg < 0).any() or (pos < 0).any():
        raise ValueError("Invalid joint counts")
    unique, index = np.unique(ids & 4095, return_inverse=True)
    if not np.array_equal(unique, item[0]) or any(
        not np.array_equal(np.bincount(index, weights=v), old)
        for v, old in zip((neg, pos), item[1:], strict=True)
    ):
        raise ValueError("Different ensemble inputs")
    keep = decisions(item, groups)[index]
    votes = ((ids[:, None] >> np.arange(12, 24)) & 1)[:, groups].sum(2)
    if required is None:
        bits = (ids[:, None] >> np.arange(12)) & 1
        total = neg + pos
        shared = (keep.T * total) @ bits
        union = (total @ keep)[:, None] + (total @ bits)[None, :] - shared
        agree = np.take_along_axis(2 * shared > union, groups, axis=1)
        required = 1 + (2 * agree.sum(1) > groups.shape[1])
    proposal = votes >= required
    replace = proposal.any(0) & ~(keep & proposal).any(0)
    return np.where(replace, proposal, keep)


def recount(item, record, groups, required):
    final = branch_decisions(item, record, groups, required)
    _, neg, pos = np.asarray(record)
    return np.stack(
        (np.full(len(groups), pos.sum()), pos @ final, (neg + pos) @ final), axis=1
    )


def collect(ref, root, main, extra, second, folder):
    branches = [read(folder / f"dim_{s}.json.xz") for s in SEEDS]
    keys = set().union(*(b.keys() for b in branches))
    groups = np.arange(12).reshape(2, 6)
    result = {}
    with ExitStack() as stack:
        streams = [
            stack.enter_context(
                lzma.open(
                    (second if i >= 6 else main if i < 2 else extra) / f"{s}.bin.xz",
                    "rb",
                )
            )
            for i, s in enumerate(SEEDS)
        ]
        for path in paths(root):
            shape = image(path).shape[:2]
            key = path.parent.name + "/" + path.stem
            packed = [f.read((int(np.prod(shape)) + 7) // 8) for f in streams]
            if key not in keys:
                continue
            masks = np.stack([unpack(b, shape) for b in packed])
            proposals = np.stack(
                [
                    unpack(bytes.fromhex(b[key]), shape)
                    if key in b
                    else np.zeros(shape, bool)
                    for b in branches
                ]
            )
            truth = (
                load_mask(root, path.parent.name, path, shape)
                if path.parent.name != "good"
                else np.zeros(shape, bool)
            )
            if joint(masks, truth) != ref[key]:
                raise ValueError("Different packed inputs")
            record = result[key] = histogram(masks, proposals, truth)
            for n in (1, 2, 3, None):
                direct = [
                    score(combine(masks[g], proposals[g], n), truth) for g in groups
                ]
                if not np.array_equal(direct, recount(ref[key], record, groups, n)):
                    raise ValueError("Different branch decision")
        if keys != result.keys() or any(f.read(1) for f in streams):
            raise ValueError("Incomplete coverage")
    return result


def compare(ref, data):
    groups = np.array(list(combinations(range(12), 6)))
    base = {k: estimate(v, groups) for k, v in ref.items()}
    for n in (0, 1, 2, 3, None):
        rows = base.copy()
        if n != 0:
            for k, v in data.items():
                rows[k] = recount(ref[k], v, groups, n)
                print(
                    n,
                    k,
                    int((rows[k] != base[k]).any(1).sum()),
                    rows[k][[0, -1]].tolist(),
                )
        reports = [
            summarize({k: v[j].tolist() for k, v in rows.items()})
            for j in range(len(groups))
        ]
        scores = np.array([r["structural_anomalies"]["dice"] for r in reports])
        if n == 0:
            previous = scores
        print(
            n,
            brief(reports[0]),
            brief(reports[-1]),
            np.median(scores),
            sum(scores > 85),
            sum(scores > previous),
            sum(scores < previous),
        )


if __name__ == "__main__":
    path = Path("normal_parts_branch_votes.json.xz")
    ref = read(Path("normal_parts_twelve_votes.json.xz"))
    if len(sys.argv) > 1:
        data = collect(ref, *map(Path, sys.argv[1:]))
        with lzma.open(path, "xt") as f:
            json.dump(data, f)
    else:
        data = read(path)
    compare(ref, data)
