"""Measure whether photo-wide visual word counts improve held-out localization."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import site_swap_inventory as inventory
from .data import read
from .site_distant_swap_dice import summarize
from .site_swap_calibration import areas, predictions


def load(root):
    def paths(group):
        return sorted((root / group).glob("*.png"))

    train = np.stack([inventory.samples(read(p)) for p in paths("train/good")])
    vocab = inventory.Vocabulary.learn(train[:-72])
    bank = inventory.encode(vocab, train)
    val = inventory.encode(
        vocab, np.stack([inventory.samples(read(p)) for p in paths("validation/good")])
    )
    photos = []
    sizes = []
    for group in ("good", "logical_anomalies"):
        for path in paths("test/" + group):
            image = read(path)
            truth = (
                np.zeros(image.shape[:2], bool)
                if group == "good"
                else load_mask(root, group, path, image.shape[:2])
            )
            sizes.append(areas(truth))
            photos.append(inventory.samples(image))
    area, hit = np.stack(sizes).transpose(1, 0, 2)
    return (bank[:-72], bank[-72:], val, inventory.encode(vocab, np.stack(photos))), (
        area,
        hit,
    )


def prepare(products, paired):
    groups = {}
    for name, (bank, source, _, _) in products.items():
        model = inventory.Inventory.learn(bank)
        data = torch.cat(
            [
                inventory.examples(model, source, seed, paired=paired)
                for seed in range(8)
            ]
        )
        groups[name] = model, data
    return groups


def folds(products, *, paired=False):
    groups = prepare(products, paired)
    for name, (model, _) in groups.items():
        others = [data for key, (_, data) in groups.items() if key != name]
        nets = [
            (inventory.fit(others, seed, local=local), local)
            for local in (True, False)
            for seed in (42, 7)
        ]
        _, _, val, test = products[name]
        yield (
            name,
            inventory.scores(model, val, nets),
            inventory.scores(model, test, nets),
        )


def records(val, test, area, hit):
    result = []
    for v, t in zip(val, test, strict=True):
        choices = predictions(v, t, 1)
        for mask in (choices[0], choices[-1]):
            result.append(
                np.stack([(mask * area).sum(1), hit.sum(1), (mask * hit).sum(1)], 1)
            )
    return np.stack(result, 1)


def report(results, truth):
    rows = []
    for name, (val, test) in results.items():
        data = records(val, test, *truth[name])
        print(name, *[v.round(3).tolist() for v in summarize(data)], flush=True)
        rows.append(data)
    print(
        "all",
        *[v.round(3).tolist() for v in summarize(np.concatenate(rows))],
        flush=True,
    )


def check(roots, *, paired=False):
    if len(roots) != 5 or len({root.resolve() for root in roots}) != 5:
        raise ValueError("Supply five distinct collections")
    groups = {}
    truth = {}
    for root in roots:
        groups[root], truth[root] = load(root)
        print(root.name, "prepared", flush=True)
    results = {k: (v, t) for k, v, t in folds(groups, paired=paired)}
    report(results, truth)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser.add_argument(
        "--paired",
        action="store_true",
        help="Also rank each edit against its original appearance",
    )
    args = parser.parse_args()
    check(args.roots, paired=args.paired)
