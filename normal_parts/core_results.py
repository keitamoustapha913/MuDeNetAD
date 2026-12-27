"""Audit the rim and interior decisions on saved votes, including ablations."""

import json
import lzma
import sys
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .open_core import OpenCore, eligible, refine
from .placement_results import (
    GROUPS,
    SEEDS,
    apply,
    compare,
    decisions,
    image,
    joint,
    load_normals,
    paths,
    read,
    replay,
    restore,
    score,
    unpack,
    vote,
)
from .split_progress import progress


def baseline(seed):
    ref, branches, shift, previous, props, record = [
        read(Path(f"normal_parts_{f}.json.xz"))
        for f in (
            "twelve_votes",
            "branch_votes",
            "shift_probe",
            f"gloss_guard_{seed}",
            f"shape_alarm_{seed}",
            f"placement_{seed}",
        )
    ]
    edits = replay(
        ref,
        branches,
        restore(
            ref,
            branches,
            apply(ref, branches, previous["edits"], shift),
            props["images"],
        ),
        shift,
        record,
    )
    return ref, branches, edits, {k: v[1] for k, v in record["data"].items()}


def possible(item, code, candidates):
    keep = decisions(item, GROUPS)
    total = np.add(*item[1:]) @ keep

    def covered(mask):
        return (
            np.bincount(np.searchsorted(item[0], code[mask]), minlength=len(keep))
            @ keep
        )

    ok = np.zeros(len(GROUPS), bool)
    for full, rim, outer, _, _ in candidates:
        ok |= eligible(total, full.sum(), covered(full), rim.sum(), covered(rim)) & (
            covered(outer) >= 0.8 * outer.sum()
        )
    return np.flatnonzero(ok), keep


def collect(root, folders, seed, ref, branches, previous, *, wide=False):
    model = OpenCore.learn(
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        seed,
        wide=wide,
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
            masks = np.stack(
                [unpack(f.read((int(np.prod(shape)) + 7) // 8), shape) for f in streams]
            )
            t = (
                load_mask(root, p.parent.name, p, shape)
                if p.parent.name != "good"
                else np.zeros(shape, bool)
            )
            if joint(masks, t) != ref[k]:
                raise ValueError("Packed vote mismatch")
            candidates = list(model.candidates(im, masks.any(0)))
            if not candidates:
                continue
            code = sum(np.int32(m) << i for i, m in enumerate(masks))
            ids, keep = possible(ref[k], code, candidates)
            if not len(ids):
                continue
            if k in branches or any(
                np.intersect1d(ids, g).size for g, _ in previous.get(k, [])
            ):
                raise ValueError(f"Need direct comparison for {k}")
            index = np.searchsorted(ref[k][0], code)
            unique, inv = np.unique(keep[:, ids].T, axis=0, return_inverse=True)
            data[k] = []
            for j, row in enumerate(unique):
                prior = row[index]
                groups = ids[inv.ravel() == j]
                outputs = [
                    refine(prior, candidates, r, c)
                    for r, c in [
                        (model.ridge[1], model.core[1]),
                        (model.ridge[1], np.inf),
                        (-np.inf, model.core[1]),
                        (model.ridge[1], -np.inf),
                    ]
                ]
                for g in np.intersect1d(groups, [0, len(GROUPS) - 1]):
                    direct = vote(masks[GROUPS[g]])
                    if not np.array_equal(direct, prior) or not np.array_equal(
                        model.refine(im, direct), outputs[0]
                    ):
                        raise ValueError("Direct mismatch")
                data[k].append(
                    [
                        groups.tolist(),
                        score(prior, t),
                        *[score(out, t) for out in outputs],
                    ]
                )
        if any(f.read(1) for f in streams):
            raise ValueError("Trailing inputs")
    return {"ridge": model.ridge[1:], "core": model.core[1:], "data": data}


def update(ref, previous, data, mode):
    edits = previous.copy()
    for k, records in data.items():
        keep = decisions(ref[k], GROUPS)
        _, neg, pos = np.array(ref[k])
        rows = np.stack((pos @ keep, (neg + pos) @ keep), axis=1)
        changes = list(previous.get(k, []))
        used = np.zeros(len(GROUPS), bool)
        for ids, _ in changes:
            used[ids] = True
        for ids, prior, *options in records:
            t, h, p = options[mode]
            if (
                used[ids].any()
                or not (rows[ids] == prior[1:]).all()
                or t != prior[0]
                or t != pos.sum()
                or not 0 <= prior[1] - h <= prior[2] - p
                or not 0 <= h <= p
            ):
                raise ValueError("Invalid correction")
            used[ids] = True
            if prior != options[mode]:
                changes.append([ids, options[mode]])
        if changes:
            edits[k] = changes
    return edits


def uncertainty(ref, branches, previous, edits):
    from .agreement_stability import estimate
    from .branch_results import recount
    from .repair_audit import change

    groups = GROUPS[[0, -1]]
    base = {
        k: recount(v, branches[k], groups, None)
        if k in branches
        else estimate(v, groups)
        for k, v in ref.items()
        if not k.startswith("logical_anomalies/")
    }
    for j, index in enumerate((0, len(GROUPS) - 1)):

        def main_rows(updates, j=j, index=index):
            rows = {k: v[j].tolist() for k, v in base.items()}
            for k, records in updates.items():
                if k in rows:
                    for ids, counts in records:
                        if index in ids:
                            rows[k] = counts
            return rows

        print("paired bootstrap", index, change(main_rows(previous), main_rows(edits)))


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    wide = "--wide" in sys.argv
    if wide:
        sys.argv.remove("--wide")
    seed = int(sys.argv[1])
    ref, branches, previous, verified = baseline(seed)
    prefix = "core" if wide else "core_local"
    path = Path(f"normal_parts_{prefix}_{seed}.json.xz")
    if len(sys.argv) > 2:
        result = collect(
            Path(sys.argv[2]),
            list(map(Path, sys.argv[3:])),
            seed,
            ref,
            branches,
            previous,
            wide=wide,
        )
        with lzma.open(path, "wt") as f:
            json.dump(result, f)
    record = read(path)
    print(record["ridge"], record["core"], list(record["data"]))
    for mode in (1, 2, 3, 0):
        print("mode", mode)
        edits = update(ref, previous, record["data"], mode)
        compare(ref, branches, previous, edits)
    uncertainty(ref, branches, previous, edits)
    progress(Path("."), edits, trimmed=True, verified=verified)
