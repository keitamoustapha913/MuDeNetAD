"""Test shared context selection on a collection excluded from weight fitting."""

import argparse
from pathlib import Path

import numpy as np

from localization_metrics import load_mask

from . import site_context_weights as context
from .data import read
from .grid_context import describe
from .site_distant_swap_dice import summarize
from .site_swap_calibration import areas


def load(root):
    def normal(split):
        return np.stack(
            [
                describe(read(p)).reshape(256, 6)
                for p in sorted((root / split / "good").glob("*.png"))
            ]
        )

    train = normal("train")
    validation = normal("validation")
    test = []
    sizes = []
    for group in ("good", "logical_anomalies"):
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            test.append(describe(image).reshape(256, 6))
            mask = (
                np.zeros(image.shape[:2], bool)
                if group == "good"
                else load_mask(root, group, path, image.shape[:2])
            )
            sizes.append(areas(mask))
    return (train, validation, np.stack(test)), np.stack(sizes).transpose(1, 0, 2)


def report(name, rows):
    for width, group in zip(
        (*context.WIDTHS, "vote"), rows.transpose(1, 0, 2, 3), strict=True
    ):
        print(name, width, [v.round(3).tolist() for v in summarize(group)], flush=True)


def benchmark(roots):
    if len(roots) != 5 or len({root.resolve() for root in roots}) != 5:
        raise ValueError("Expected five different collections")
    groups = {root: load(root) for root in roots}
    models = {root: context.prepare(data[0]) for root, (data, _) in groups.items()}
    combined = []
    print("position, strongest, uniform, learned 42, learned 7", flush=True)
    for root, ((_, validation, test), truth) in groups.items():
        networks = [context.transfer(models, root, s) for s in (42, 7)]
        loss, rows = context.compare(models[root][0], validation, test, truth, networks)
        print(
            root.name,
            "validation, shifted, peak hits",
            loss.round(5).tolist(),
            flush=True,
        )
        report(root.name, rows)
        combined.append(rows)
    report("all", np.concatenate(combined))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    benchmark(parser.parse_args().roots)
