import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_weave_edge import learn, predict
from context_weave_overlap import check, histogram
from context_weave_vote import combine


def run(roots, index):
    peers = [root for i, root in enumerate(roots) if i != index]
    nets = [learn(peers, s) for s in (42, 7)]
    old = json.loads(Path(f"context_weave_overlap_{index}.txt").read_text())[1]

    def review(im, masks, truth):
        base, a, b = masks
        idx = base & ~combine(base, a, b, "trim")
        counts = histogram(masks, truth)
        if not idx.any():
            return counts, []
        votes = [predict(net, im, base, a | b, idx) for net in nets]

        def bins(x):
            group = np.searchsorted([0.01, 0.05, 0.2, 0.5], x, side="right")
            return [
                np.bincount(group, minlength=5).tolist(),
                np.bincount(group[truth[idx]], minlength=5).tolist(),
            ]

        return counts, [bins(x) for x in [*votes, np.mean(votes, 0), np.max(votes, 0)]]

    name, records = check(roots, index, review)
    if {k: d for k, (d, _) in records.items()} != old:
        raise ValueError("Spatial votes did not reproduce")
    return name, {k: r for k, (_, r) in records.items() if r}


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(list(map(Path, sys.argv[2:])), int(sys.argv[1])), separators=(",", ":")
        )
    )
