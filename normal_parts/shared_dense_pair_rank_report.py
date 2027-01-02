"""Compare relative length estimates on previously selected mobile inventory."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import shared_occurrences as occ
from .data import read
from .shared_arcs import sample
from .shared_dense_extent import learn as learn_extent
from .shared_dense_pair_rank import compare
from .shared_dense_sector import compare as sectors
from .shared_dense_silhouette_report import report
from .shared_dense_spans import fit_space, learn, measure
from .shared_free_space import Review
from .shared_palette_refine_report import load_prior, unpack


def evaluate(root, archives, extension=None):
    train = sorted(root.glob("train/good/*.png"))[:96]
    valid = sorted(root.glob("validation/good/*.png"))
    test = sorted(root.glob("test/*/*.png"))
    paths = train + valid + test
    shape = read(train[0]).shape[:2]
    x = occ.gray(train)
    _, templates, n = occ.discover(x)
    k = templates.shape[-1]
    scale = np.array(shape[::-1]) / [128, 96]
    size = round(k * scale[0] * 0.6)
    nt = len(train)
    held = nt + len(valid)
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
    for seed, path in archives:
        net = occ.train(x, templates, n, seed)
        scores, points = occ.fine(occ.gray(paths, 2), net, k)
        centers = (points[:, :n].numpy()[:, :, ::-1] + 0.5) * scale - 0.5
        fields = np.stack(
            [sample(read(p), pts, size) for p, pts in zip(paths, centers, strict=True)]
        )
        archive = load_prior(path)
        prior = [
            unpack(archive[root.name, seed, str(p.relative_to(root))], shape)
            for p in test
        ]
        baseline = sectors(
            fields,
            scores[:, :n].numpy(),
            centers,
            len(train),
            len(train) + len(valid),
            prior,
            seed,
            round(scale[0] / 2),
        )
        prior = baseline["joint"]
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
        outputs = dict(
            compare(
                profiles,
                angles,
                rows,
                network.distance,
                model.sizes,
                model.radius,
                nt,
                held,
                prior,
                seed,
            )
        )
        if extension is not None:
            prior = outputs["both"]
            outputs = dict(
                extension(
                    gray,
                    profiles,
                    angles,
                    rows,
                    network.distance,
                    model.sizes,
                    model.radius,
                    nt,
                    held,
                    prior,
                    seed,
                )
            )
            prior = outputs.pop("prior", prior)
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
