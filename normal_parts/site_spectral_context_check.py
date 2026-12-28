"""Hold out each collection in turn and measure context over real logical defects."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .grid_context import describe
from .site_agreement_check import normal, overlap
from .site_spectral_context import Context, fit


def prepare(train, val):
    model = Context.learn(train)
    return model, Context.learn(train, scramble=True), model.examples(val)


def compare(models, root, val, test, seed):
    model, control, _ = models[root]
    groups = [v[2] for k, v in models.items() if k != root]
    net = fit(groups, seed)
    gains = model.gains(net)
    analytic = model.analytic(0.25)
    grids = np.stack([x for x, _ in test])
    scores = {
        "marginal": np.linalg.norm((grids - model.center) / model.scale, axis=-1),
        "statistical": model.score(grids, analytic, 0),
        "statistical_refined": model.score(grids, analytic),
        "network": model.score(grids, gains, 0),
        "shuffled": control.score(grids, control.gains(net)),
        "network_refined": model.score(grids, gains),
    }
    limit = np.quantile(model.score(val, gains).max((1, 2)), 0.95)
    maps = np.stack(list(scores.values()), axis=1)
    recall = np.stack(
        [overlap(s, truth) for s, (_, truth) in zip(maps, test, strict=True)]
    )
    counts = []
    for field, (_, truth) in zip(scores["network_refined"], test, strict=True):
        pred = (
            cv.resize(
                (field > limit).astype("B"),
                truth.shape[::-1],
                interpolation=cv.INTER_NEAREST,
            )
            > 0
        )
        counts.append([truth.sum(), (truth & pred).sum(), pred.sum()])
    return tuple(scores), recall, limit, np.array(counts), gains


def observations(root):
    for path in sorted(root.glob("test/logical_anomalies/*.png")):
        image = read(path)
        yield describe(image), load_mask(root, path.parent.name, path, image.shape[:2])


def run(roots):
    if len({root.resolve() for root in roots}) != 5:
        raise ValueError("Supply five distinct collections")
    validation = {root: normal(root, "validation") for root in roots}
    models = {root: prepare(normal(root, "train"), validation[root]) for root in roots}
    all_rows = {42: [], 7: []}
    for root in roots:
        test = list(observations(root))
        good = normal(root, "test")
        for seed, rows in all_rows.items():
            names, recall, limit, counts, gains = compare(
                models, root, validation[root], test, seed
            )
            masks = models[root][0].score(good, gains) > limit
            alarms = masks.any((1, 2)).sum()
            good_area = 0
            for path, mask in zip(
                sorted(root.glob("test/good/*.png")), masks, strict=True
            ):
                if mask.any():
                    good_area += int(
                        cv.resize(
                            mask.astype("B"),
                            read(path).shape[1::-1],
                            interpolation=cv.INTER_NEAREST,
                        ).sum()
                    )
            t, h, p = counts.sum(0)
            print(
                root.name,
                seed,
                len(test),
                np.round(100 * recall.mean(0), 3),
                "alarms",
                alarms,
                len(good),
                "pooled Dice",
                round(200 * h / (t + p + good_area), 3),
                flush=True,
            )
            rows.extend(recall)
        del test
    print(names)
    for seed, rows in all_rows.items():
        print(seed, len(rows), np.round(100 * np.mean(rows, 0), 3))
        scores = np.asarray(rows)
        for key in ("marginal", "statistical_refined", "shuffled"):
            delta = 100 * (
                scores[:, names.index("network_refined")] - scores[:, names.index(key)]
            )
            samples = np.random.default_rng(59).choice(delta, (2000, len(delta)))
            print(seed, key, delta.mean(), np.quantile(samples.mean(1), [0.025, 0.975]))


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    run(parser.parse_args().roots)
