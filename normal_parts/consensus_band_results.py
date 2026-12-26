"""Replay contour completion on distinct consensus masks for all six-fit groups."""

import json
import lzma
import sys
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .agreement_stability import decisions, estimate
from .branch_results import branch_decisions, combine, histogram, recount
from .consensus_band import Completion, extend
from .data import load_normals
from .data import read as image
from .independent_results import SEEDS, brief, joint
from .substance_results import read, summarize
from .warning_cache import paths, score, unpack

GROUPS = np.array(list(combinations(range(12), 6)))


def replay(root, folders, dim, seed, ref, branches, refine=None):
    model = Completion.learn(load_normals(root / "train/good"), seed)
    proposals = [read(dim / f"dim_{s}.json.xz") for s in SEEDS]
    edits = {}
    seen = set()
    with ExitStack() as stack:
        streams = [
            stack.enter_context(
                lzma.open(
                    folders[0 if i < 2 else 1 if i < 6 else 2] / f"{s}.bin.xz", "rb"
                )
            )
            for i, s in enumerate(SEEDS)
        ]
        for p in paths(root):
            im = image(p)
            shape = im.shape[:2]
            k = p.parent.name + "/" + p.stem
            seen.add(k)
            masks = np.stack(
                [unpack(f.read((int(np.prod(shape)) + 7) // 8), shape) for f in streams]
            )
            extra = np.stack(
                [
                    unpack(bytes.fromhex(b[k]), shape)
                    if k in b
                    else np.zeros(shape, bool)
                    for b in proposals
                ]
            )
            truth = (
                load_mask(root, p.parent.name, p, shape)
                if p.parent.name != "good"
                else np.zeros(shape, bool)
            )
            if (
                joint(masks, truth) != ref[k]
                or (extra.any() and histogram(masks, extra, truth) != branches[k])
                or (not extra.any() and k in branches)
            ):
                raise ValueError(f"Input mismatch {k}")
            union = (masks | extra).any(0)
            if not union.any():
                continue
            bands = [
                b
                for b in model.bands(im, union)
                if 3 * np.count_nonzero(b & union) > np.count_nonzero(b)
            ]
            if not bands and refine is None:
                continue
            record = branches.get(k, ref[k])
            keep = (
                branch_decisions(ref[k], record, GROUPS, None)
                if k in branches
                else decisions(record, GROUPS)
            )
            code = sum(np.int32(m) << j for j, m in enumerate([*masks, *extra]))
            index = np.searchsorted(record[0], code)
            unique, inv = np.unique(keep.T, axis=0, return_inverse=True)
            changes = []
            for j, row in enumerate(unique):
                prior = row[index]
                out = extend(prior, bands)
                if refine is not None:
                    out = refine(im, out)
                if not np.array_equal(prior, out):
                    changes.append(
                        [np.flatnonzero(inv == j).tolist(), score(out, truth)]
                    )
            for i in [0, -1]:
                g = GROUPS[i]
                direct = combine(masks[g], extra[g])
                prior = keep[:, i][index]
                if not np.array_equal(prior, direct) or not np.array_equal(
                    model.predict(im, direct), extend(prior, bands)
                ):
                    raise ValueError(f"Replay mismatch {k}")
            if changes:
                edits[k] = changes
        if seen != ref.keys() or any(f.read(1) for f in streams):
            raise ValueError("Incomplete replay")
    return edits


def compare(ref, branches, edits):
    rows = {
        k: recount(v, branches[k], GROUPS, None)
        if k in branches
        else estimate(v, GROUPS)
        for k, v in ref.items()
    }
    for stage in ("before", "after"):
        if stage == "after":
            for k, changes in edits.items():
                print(k, sum(len(ids) for ids, _ in changes))
                for ids, counts in changes:
                    rows[k][ids] = counts
        reports = [
            summarize({k: v[j].tolist() for k, v in rows.items()})
            for j in range(len(GROUPS))
        ]
        values = np.array([r["structural_anomalies"]["dice"] for r in reports])
        if stage == "before":
            base = values
        print(
            stage,
            brief(reports[0]),
            brief(reports[-1]),
            np.median(values),
            sum(values > 85),
            sum(values > base),
            sum(values < base),
        )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    ref = read(Path("normal_parts_twelve_votes.json.xz"))
    branches = read(Path("normal_parts_branch_votes.json.xz"))
    path = Path(sys.argv[1])
    if len(sys.argv) > 2:
        root, main, extra, second, dim = map(Path, sys.argv[3:])
        edits = replay(
            root, [main, extra, second], dim, int(sys.argv[2]), ref, branches
        )
        with lzma.open(path, "xt") as f:
            json.dump(edits, f)
    compare(ref, branches, read(path))
