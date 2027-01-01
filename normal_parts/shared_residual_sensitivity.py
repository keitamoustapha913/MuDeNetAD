"""Cross random seeds on healthy examples, keeping compact proposals fixed."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from . import shared_occurrences as occ
from . import shared_residual_lengths as lengths
from .data import read
from .shared_part_mix import support
from .shared_residual_sets import Residual


def audit(root):
    train = sorted((root / "train/good").glob("*.png"))[:96]
    valid = sorted((root / "validation/good").glob("*.png"))
    x = occ.gray(train)
    _, w, count = occ.discover(x)
    k = w.shape[-1]
    compact = occ.train(x, w, count, 42)
    _, pp = occ.fine(occ.gray(train, 2), compact, k)
    _, vp = occ.fine(occ.gray(valid, 2), compact, k)
    area = support(x, pp[:, :count])
    centers = torch.cat([pp[:, :count], vp[:, :count]]).numpy()
    for seed in [42, 7]:
        rest = Residual.learn(
            map(read, train + valid), centers, area, k, len(train), seed
        )
        samples = [
            lengths.observe(rest, read(path), points)
            for path, points in zip(train + valid, centers, strict=True)
        ]
        ts = lengths.templates(list(lengths.isolated(samples[: len(train)])))
        if not ts:
            raise ValueError("This audit needs two length modes")
        pairs = [lengths.pair(sample, ts) for sample in samples]
        groups = (pairs[: len(train)], pairs[len(train) :])
        counts = [
            sum(int(p is not None and p[2].sum().item() == 1) for p in group)
            for group in groups
        ]
        active = all(c >= 0.7 * len(g) for c, g in zip(counts, groups, strict=True))
        xpair = torch.stack([p[1] for p in pairs if p is not None])
        y = torch.stack([p[2] for p in pairs if p is not None])
        n = sum(p is not None for p in groups[0])
        # Include rejected proposals only here to show why the gate matters.
        for classifier in [42, 7]:
            net = lengths.fit(xpair[:n], y[:n], classifier)
            high, second = lengths.confidence(net, xpair, y).topk(2).values.tolist()
            print(
                seed,
                classifier,
                *counts,
                int(active),
                f"{high:.3f}",
                f"{second:.3f}",
                flush=True,
            )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    audit(Path(sys.argv[1]))
