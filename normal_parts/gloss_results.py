"""Audit the two-view lighting veto against every distinct mask with sufficient overlap."""

import json
import lzma
import sys
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .consensus_band_results import (
    GROUPS,
    SEEDS,
    branch_decisions,
    decisions,
    image,
    load_normals,
    paths,
    read,
    unpack,
)
from .gloss import Gloss, simulate
from .spill_results import compare


def audit(model, root, folders, dim, ref, branches, previous, seed):
    from localization_metrics import load_mask

    from .consensus_band import Completion, extend
    from .spill import correct, fit
    from .warning_cache import score

    completion = spill = None
    expansions = read(Path("normal_parts_consensus_band.json.xz"))
    proposals = [read(dim / f"dim_{s}.json.xz") for s in SEEDS]
    edits = previous.copy()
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
            masks = [
                unpack(f.read((int(np.prod(shape)) + 7) // 8), shape) for f in streams
            ]
            extra = [
                unpack(bytes.fromhex(b[k]), shape) if k in b else np.zeros(shape, bool)
                for b in proposals
            ]
            record = branches.get(k, ref[k])
            code = sum(np.int32(m) << j for j, m in enumerate([*masks, *extra]))
            ids, index, areas = np.unique(
                code.ravel(), return_inverse=True, return_counts=True
            )
            if not np.array_equal(ids, record[0]) or not np.array_equal(
                areas, np.add(*record[1:])
            ):
                raise ValueError(f"Input mismatch {k}")
            if not ids.max():
                continue
            lights = model.lights(im)
            if not lights.any():
                continue
            keep = (
                branch_decisions(ref[k], record, GROUPS, None)
                if k in branches
                else decisions(record, GROUPS)
            )
            index = index.reshape(shape)
            inside = np.bincount(index[lights], minlength=len(ids))
            sizes = areas @ keep
            upper = inside @ keep
            for ids2, counts in expansions.get(k, []):
                upper[ids2] += counts[2] - sizes[ids2]
            for ids2, counts in previous.get(k, []):
                sizes[ids2] = counts[2]
            eligible = np.flatnonzero((sizes > 0) & (2 * upper > sizes))
            if not len(eligible):
                continue
            unique, inv = np.unique(keep[:, eligible].T, axis=0, return_inverse=True)
            selected = []
            if k in previous:
                truth = (
                    load_mask(root, p.parent.name, p, shape)
                    if p.parent.name != "good"
                    else np.zeros(shape, bool)
                )
                if completion is None:
                    train = load_normals(root / "train/good")
                    completion = Completion.learn(train, seed)
                    spill = fit(train, seed)
                bands = list(completion.bands(im, code > 0))

            for j, row in enumerate(unique):
                prior = row[index]
                if k in previous:
                    prior = correct(spill, im, extend(prior, bands))
                    counts = score(prior, truth)
                    for g in eligible[inv.ravel() == j]:
                        expected = next(
                            (v for ii, v in previous[k] if g in ii),
                            [
                                sum(record[2]),
                                np.dot(record[2], row),
                                np.dot(areas, row),
                            ],
                        )
                        if counts != expected:
                            raise ValueError(f"Upstream mismatch {k}")
                if 2 * np.count_nonzero(prior & lights) > prior.sum() and model.reject(
                    im, prior
                ):
                    selected.extend(eligible[inv.ravel() == j].tolist())
            print(k, len(eligible), len(selected), flush=True)
            if selected:
                keep_ids = set(selected)
                edits[k] = [[sorted(selected), [sum(record[2]), 0, 0]]] + [
                    [sorted(set(ii) - keep_ids), c]
                    for ii, c in previous.get(k, [])
                    if set(ii) - keep_ids
                ]
        if seen != ref.keys() or any(f.read(1) for f in streams):
            raise ValueError("Incomplete replay")
    return edits


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    ref = read(Path("normal_parts_twelve_votes.json.xz"))
    branches = read(Path("normal_parts_branch_votes.json.xz"))
    soft = "--soft" in sys.argv
    if soft:
        sys.argv.remove("--soft")
    path = Path(sys.argv[1])
    seed = int(sys.argv[2])
    previous = read(Path(f"normal_parts_spill_{seed}.json.xz"))
    if len(sys.argv) > 3:
        root, main, extra, second, dim = map(Path, sys.argv[3:])
        val = load_normals(root / "validation/good")
        model = Gloss.learn(load_normals(root / "train/good"), val, seed, soft=soft)
        if soft:
            from .gloss_control import check

            for control in (13, 31):
                print("control", seed, control, check(model, val, control), flush=True)
        z = model.scores(np.stack(list(simulate(val, seed + 2, 300))))
        print(
            seed,
            model.level,
            model.limit,
            model.recall,
            (z[::2] > model.limit).sum(),
            (z[1::2] > model.limit).sum(),
            flush=True,
        )
        edits = audit(
            model, root, [main, extra, second], dim, ref, branches, previous, seed
        )
        with lzma.open(path, "xt") as f:
            json.dump(edits, f)
    compare(ref, branches, previous, read(path))
