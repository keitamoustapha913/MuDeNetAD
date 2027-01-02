"""Refit the part detectors and measure residual texture on mobile inventory photos."""

import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import shared_occurrences as occ
from .data import read
from .shared_dense_archive import write_masks
from .shared_dense_residual import compare, surplus
from .shared_dense_silhouette_report import report
from .shared_dense_spans import fit_space, learn, measure
from .shared_free_space import Review
from .shared_palette_refine_report import load_prior, unpack
from .shared_rhythm import spectrum


def evaluate(root, archives, save_to=None):
    train = sorted(root.glob("train/good/*.png"))[:96]
    valid = sorted(root.glob("validation/good/*.png"))
    test = sorted(root.glob("test/*/*.png"))
    nt = len(train)
    held = nt + len(valid)
    paths = train + valid + test
    healthy = list(map(read, paths[:held]))
    gray = np.stack(
        [
            cv.resize(
                cv.cvtColor(read(p), cv.COLOR_BGR2GRAY),
                None,
                fx=0.5,
                fy=0.5,
                interpolation=cv.INTER_AREA,
            )
            for p in paths
        ]
    )
    x = occ.gray(train)
    _, templates, n = occ.discover(x)
    k = templates.shape[-1]
    fields = [spectrum(read(p)) for p in paths]
    for seed, path in archives:
        review = Review.learn(healthy[:nt], healthy[nt:], seed)
        if review is None:
            raise ValueError("No stable enclosure")
        net = occ.train(x, templates, n, seed)
        _, points = occ.fine(occ.gray(paths, 2), net, k)
        space = fit_space(gray[:nt], review.area, k)
        compact = (points[:, :n].numpy()[:, :, ::-1] + 0.5) * [
            gray.shape[2] / 128,
            gray.shape[1] / 96,
        ]
        compact = [np.c_[p, np.ones(n)] for p in compact]
        model = learn(gray, compact, space, nt, seed)
        if model is None:
            raise ValueError("No stable pair")
        rows = measure(gray, model)
        archive = load_prior(path)
        prior = [
            unpack(
                archive[root.name, seed, str(p.relative_to(root))], review.area.shape
            )
            for p in test
        ]

        def free(i, review=review):
            return review.options(read(test[i]), review.area)["joint"]

        results = {"prior": prior}
        for name, bands, changed, out in compare(
            fields, rows, compact, space, model.sizes, nt, held, prior, free
        ):
            yield f"{root.name} {seed} {name} bands {bands} changed {changed}"
            results[name] = out
        if "joint" in results:
            for name, changed, out in surplus(
                rows, held, model.sizes, results["joint"]
            ):
                yield f"{root.name} {seed} {name} changed {changed}"
                results[name] = out
        if save_to is not None:
            with lzma.open(
                save_to / f"shared_dense_residual_{seed}.txt.xz", "xt"
            ) as stream:
                write_masks(root, seed, results["distinct"], stream)
        yield from report(root, seed, test, results)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    args = sys.argv[2:]
    destination = None
    if args[:1] == ["--save-to"]:
        destination = Path(args[1])
        args = args[2:]
    archives = [
        (int(seed), path) for seed, path in zip(args[::2], args[1::2], strict=True)
    ]
    for line in evaluate(Path(sys.argv[1]), archives, destination):
        print(line, flush=True)
