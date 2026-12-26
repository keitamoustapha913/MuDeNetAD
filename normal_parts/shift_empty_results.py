"""Evaluate unanimous silence on shifted photos against the previous votes."""

from pathlib import Path

import numpy as np

from .consensus_band_results import GROUPS, SEEDS, estimate, read, recount
from .shift_results import weights
from .spill_results import compare


def apply(ref, branches, previous, shift):
    weights(shift, ref)
    edits = previous.copy()
    for k, item in ref.items():
        shifted = np.array([shift[str(s)]["images"][k][1] for s in SEEDS])
        silent = (shifted[GROUPS] == 0).all(1)
        if not silent.any():
            continue
        rows = (
            recount(item, branches[k], GROUPS, None)
            if k in branches
            else estimate(item, GROUPS)
        )
        for group, counts in previous.get(k, []):
            rows[group] = counts
        erase = np.flatnonzero(silent & (rows[:, 2] > 0))
        if not len(erase):
            continue
        edits[k] = [[erase.tolist(), [sum(item[2]), 0, 0]]] + [
            [sorted(set(ii) - set(erase)), c]
            for ii, c in previous.get(k, [])
            if set(ii) - set(erase)
        ]
    return edits


if __name__ == "__main__":
    from .split_progress import progress

    root = Path(".")
    ref = read(root / "normal_parts_twelve_votes.json.xz")
    branches = read(root / "normal_parts_branch_votes.json.xz")
    shift = read(root / "normal_parts_shift_probe.json.xz")
    for s in (42, 1042):
        previous = read(root / f"normal_parts_gloss_guard_{s}.json.xz")["edits"]
        edits = apply(ref, branches, previous, shift)
        print(s)
        compare(ref, branches, previous, edits)
        progress(root, edits, trimmed=True)
