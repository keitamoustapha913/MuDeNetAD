"""Check which end each network selected and replay against fixed starting masks."""

import numpy as np

from context_extent_report import results
from context_mixture_report import load


def choices(rows, expected):
    total, count, accuracy, offsets, proposals = load("context_truncation.txt")
    if total != len(rows) or proposals.keys() != expected.keys():
        raise ValueError("Different proposal coverage")
    print("Validation", count, accuracy, offsets)
    methods = {"seed42": {}, "seed7": {}, "average": {}, "centered": {}, "resolve": {}}
    for key, (scores, masks) in proposals.items():
        votes = np.asarray(scores)
        if votes.shape not in ((2, 1), (2, 2)) or not np.isfinite(votes).all():
            raise ValueError("Invalid votes")
        centered = (votes - np.mean(offsets, axis=1)[:, None]).mean(0)
        reference = rows[key][1]
        for name, counts, values in zip(
            methods, masks, [*votes, votes.mean(0), centered, centered], strict=True
        ):
            n, h, p = counts
            if n != reference["space"][0] or not 0 <= h <= min(n, p):
                raise ValueError("Invalid counts")
            if (values >= 0).all() and counts != reference["matched_forward"]:
                raise ValueError("Forward mismatch")
            if (values < 0).all() and counts != reference["matched_reverse"]:
                raise ValueError("Reverse mismatch")
            methods[name][key] = [1, counts]
    return methods


if __name__ == "__main__":
    for row in results(choices):
        print(*row)
