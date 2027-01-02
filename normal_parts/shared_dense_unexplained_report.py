"""Compare remaining material after accounting for the mobile inventory."""

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import shared_occurrences as occ
from .data import read
from .shared_dense_extent import learn as learn_extent
from .shared_dense_silhouette_report import report
from .shared_dense_spans import fit_space, learn, measure
from .shared_dense_unexplained import compare
from .shared_free_space import Review
from .shared_palette_refine_report import load_prior, unpack


@dataclass
class InventoryRun:
    seed: int
    test: list[Path]
    full: np.ndarray
    area: np.ndarray
    centers: np.ndarray
    rows: np.ndarray
    angles: np.ndarray
    lengths: np.ndarray
    sizes: np.ndarray
    radius: int
    nt: int
    held: int
    prior: list[np.ndarray]


def refits(root, archives):
    train = sorted(root.glob("train/good/*.png"))[:96]
    valid = sorted(root.glob("validation/good/*.png"))
    test = sorted(root.glob("test/*/*.png"))
    paths = train + valid + test
    shape = read(train[0]).shape[:2]
    x = occ.gray(train)
    _, templates, n = occ.discover(x)
    k = templates.shape[-1]
    scale = np.array(shape[::-1]) / [128, 96]
    nt = len(train)
    held = nt + len(valid)
    healthy = list(map(read, paths[:held]))
    full = np.stack([cv.cvtColor(read(p), cv.COLOR_BGR2GRAY) for p in paths])
    gray = np.stack(
        [cv.resize(g, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA) for g in full]
    )
    for seed, path in archives:
        net = occ.train(x, templates, n, seed)
        _, points = occ.fine(occ.gray(paths, 2), net, k)
        centers = (points[:, :n].numpy()[:, :, ::-1] + 0.5) * scale - 0.5
        archive = load_prior(path)
        prior = [
            unpack(archive[root.name, seed, str(p.relative_to(root))], shape)
            for p in test
        ]
        review = Review.learn(healthy[:nt], healthy[nt:], seed)
        if review is None:
            raise ValueError("No stable enclosure")
        space = fit_space(gray[:nt], review.area, k)
        compact = [np.c_[p, np.ones(n)] for p in (centers + 0.5) / 2]
        model = learn(gray, compact, space, nt, seed)
        if model is None:
            raise ValueError("No stable pair")
        rows = measure(gray, model)
        network = learn_extent(gray, compact, space, nt, model, seed)
        angles, profiles = map(
            np.stack,
            zip(
                *(
                    network.predict(im, row[:2, 3:5])
                    for im, row in zip(gray, rows, strict=True)
                ),
                strict=True,
            ),
        )
        lengths = network.distance[(profiles - 0.5).cumsum(-1).argmax(-1)]
        yield InventoryRun(
            seed,
            test,
            full,
            review.area,
            centers,
            rows,
            angles,
            lengths,
            model.sizes,
            model.radius,
            nt,
            held,
            prior,
        )


def evaluate(root, archives, extension=None):
    for run in refits(root, archives):
        seed, test, prior = run.seed, run.test, run.prior
        inputs = (
            run.full,
            run.area,
            run.centers,
            run.rows,
            run.angles,
            run.lengths,
            run.radius,
        )
        outputs = compare(*inputs, run.held, prior)
        if extension is not None:
            prior = outputs["adaptive"]
            outputs = extension(*inputs, run.nt, run.held, prior, seed)
        for name, masks in outputs.items():
            changed = [
                str(p.relative_to(root))
                for p, a, b in zip(test, prior, masks, strict=True)
                if not np.array_equal(a, b)
            ]
            yield f"{root.name} {seed} {name} changed {changed}"
        yield from report(root, seed, test, {"prior": prior, **outputs})


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    args = sys.argv[2:]
    archives = [
        (int(seed), path) for seed, path in zip(args[::2], args[1::2], strict=True)
    ]
    for line in evaluate(Path(sys.argv[1]), archives):
        print(line, flush=True)
