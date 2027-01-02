"""Compare repeat spacing with learned dimming on archived mobile predictions."""

import sys
from functools import partial
from pathlib import Path

import cv2 as cv
import torch

from .data import read
from .shared_dense_lines_report import evaluate
from .shared_dense_silhouette_report import report
from .shared_dense_texture import calibrated, compare, outlines, patterns


def prepare(directory, train, valid, test, width, depth):
    rows = [patterns(im, depth, width) for im in train + valid]
    rows.extend(patterns(read(p), depth, width) for p in test)

    more = sorted(directory.glob("train/good/*.png"))[len(train) :]
    extra = [f for p in more for _, f in patterns(read(p), depth, width)[1]]

    def check(seed):
        return calibrated(rows, len(train), len(train) + len(valid), extra, seed)

    def review(root, seed, prior):
        outputs = {"prior": prior}
        for name, changed, masks in compare(
            rows,
            len(train),
            len(train) + len(valid),
            seed,
            prior,
            width,
            lambda i: read(test[i]),
        ):
            yield f"{root.name} {seed} {name} changed {changed}"
            outputs[name] = masks
        for name, hits in zip(
            ("global", "per_band", "confirmed"), check(seed), strict=True
        ):
            masks = list(outputs["spacing"])
            for i, row in hits.items():
                masks[i] = outlines(read(test[i]), row, width)[-1]
            yield f"{root.name} {seed} {name} changed {sorted(hits)}"
            outputs[name] = masks
        yield from report(root, seed, test, outputs)
        if seed == 42:
            for other in (17, 99, 123, 1, 2, 3, 4, 5):
                decisions = [sorted(hits) for hits in check(other)]
                yield f"{root.name} dim_only {other} global per_band confirmed {decisions}"

    return review


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    archives = [
        (int(seed), path)
        for seed, path in zip(sys.argv[2::2], sys.argv[3::2], strict=True)
    ]
    for line in evaluate(
        Path(sys.argv[1]), archives, partial(prepare, Path(sys.argv[1]))
    ):
        print(line, flush=True)
