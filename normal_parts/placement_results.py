"""Audit mutually exclusive paired warnings across all six-fit subsets."""

import json
import lzma
import sys
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .agreement_inspector import vote
from .agreement_stability import decisions
from .branch_results import branch_decisions
from .consensus_band_results import (
    GROUPS,
    SEEDS,
    image,
    joint,
    load_normals,
    paths,
    score,
    unpack,
)
from .placed_mask import Placement, alternatives, consistent, review, rivals
from .shape_alarm_results import restore
from .shift_empty_results import apply, compare, read


def overlap(item):
    ids, neg, pos = np.array(item)
    bits = (ids[:, None] >> np.arange(12)) & 1
    return bits, bits.T @ ((neg + pos)[:, None] * bits)


def collect(root, folders, seed, ref, shift):
    model = Placement.learn(
        load_normals(root / "train/good"), load_normals(root / "validation/good"), seed
    )
    data = {}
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
            k = p.parent.name + "/" + p.stem
            im = image(p)
            shape = im.shape[:2]
            packed = [f.read((int(np.prod(shape)) + 7) // 8) for f in streams]
            if not len(rivals(overlap(ref[k])[1])):
                continue
            masks = np.stack([unpack(b, shape) for b in packed])
            t = (
                load_mask(root, p.parent.name, p, shape)
                if p.parent.name != "good"
                else np.zeros(shape, bool)
            )
            if joint(masks, t) != ref[k]:
                raise ValueError("Packed vote mismatch")
            features = model.evaluate(im, masks)
            direct = []
            for g in GROUPS[[0, -1]]:

                def stable(i, g=g, k=k):
                    return consistent(shift[str(SEEDS[g[i]])]["images"][k])

                out = review(
                    masks[g],
                    vote(masks[g]),
                    [features[i] for i in g],
                    model.aspect,
                    stable,
                )
                direct.append(score(out, t))
            data[k] = [features, direct]
        if any(f.read(1) for f in streams):
            raise ValueError("Trailing inputs")
    return {"aspect": model.aspect, "validation": model.held.tolist(), "data": data}


def replay(ref, branches, previous, shift, record, *, check=1, neural=True):
    edits = previous.copy()
    for k, item in ref.items():
        bits, shared = overlap(item)
        if not len(rivals(shared)):
            continue
        features, direct = record["data"][k]
        if not neural:
            features = [[row[0], -1] if row else None for row in features]
        stable = [consistent(shift[str(s)]["images"][k]) for s in SEEDS]
        _, neg, pos = np.array(item)
        keep = decisions(item, GROUPS)
        areas = neg + pos
        total = areas @ keep
        coverage = bits.T @ (areas[:, None] * keep)
        best = np.zeros(len(GROUPS))
        selected = np.zeros_like(keep)
        for i, j, u, v in alternatives(shared, features, record["aspect"]):
            if int(stable[u]) + int(stable[v]) < check:
                continue
            use = np.isin(GROUPS, [i, j, u, v]).sum(1) == 4
            for index in (i, j):
                use &= 3 * coverage[index] > total + shared[index, index]
            use &= (coverage[u] + coverage[v]) == 0
            agreement = shared[u, v] / (shared[u, u] + shared[v, v] - shared[u, v])
            use &= agreement > best
            best[use] = agreement
            selected[:, use] = (bits[:, u] | bits[:, v])[:, None]
        if best.any() and (k in branches or k in previous):
            # A different area proves the integrated warning differs from the vote.
            current = total.copy()
            if k in branches:
                rec = branches[k]
                branch = branch_decisions(item, rec, GROUPS, None)
                current = np.add(*rec[1:]) @ branch
                index = np.searchsorted(item[0], np.array(rec[0]) & 4095)
                best[(branch != keep[index]).any(0)] = 0
            for ids, counts in previous.get(k, []):
                if ((current[ids] == counts[2]) & (best[ids] > 0)).any():
                    raise ValueError(f"Need direct comparison for {k}")
                best[ids] = 0
        final = np.where(best > 0, selected, keep)
        result = np.stack(
            (np.full(len(GROUPS), pos.sum()), pos @ final, areas @ final), 1
        )
        if check == 1 and neural and not np.array_equal(result[[0, -1]], direct):
            raise ValueError(f"Direct mismatch {k}")
        if not best.any():
            continue

        unique, inv = np.unique(result[best > 0], axis=0, return_inverse=True)
        edits[k] = [
            [np.flatnonzero(best > 0)[inv.ravel() == j].tolist(), row.tolist()]
            for j, row in enumerate(unique)
        ] + previous.get(k, [])
    return edits


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    seed = int(sys.argv[1])
    path = Path(f"normal_parts_placement_{seed}.json.xz")
    ref, branches, shift, previous, props = [
        read(Path(f"normal_parts_{f}.json.xz"))
        for f in (
            "twelve_votes",
            "branch_votes",
            "shift_probe",
            f"gloss_guard_{seed}",
            f"shape_alarm_{seed}",
        )
    ]
    previous = restore(
        ref, branches, apply(ref, branches, previous["edits"], shift), props["images"]
    )
    if len(sys.argv) > 2:
        data = collect(
            Path(sys.argv[2]), list(map(Path, sys.argv[3:])), seed, ref, shift
        )
        with lzma.open(path, "xt") as f:
            json.dump(data, f)
    record = read(path)
    held = np.array(record["validation"])
    print("validation", len(held), sum(held[:, 0] > 0), np.sum(held[:, 1:] < 0))
    for check, neural in ((1, False), (0, True), (2, True), (1, True)):
        print("shift check", check, "neural", neural)
        edits = replay(
            ref, branches, previous, shift, record, check=check, neural=neural
        )
        compare(ref, branches, previous, edits)

    from .split_progress import progress

    verified = {k: v[1] for k, v in record["data"].items()}
    progress(Path("."), edits, trimmed=True, verified=verified)
