"""Independently verify live predictions against the seven stage archives."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import edge_agreement_results as edge
from . import item_indent_results as indent
from . import pair_compatibility_results as pair
from . import part_displacement_results as part
from . import path_material_results as path_stage
from .data import read
from .live_review import Review
from .logical_scan_check import count
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .pose_shortfall import SEEDS
from .role_vacancy_check import GROUPS


def measure(root):
    models = Review.learn(root)
    data = {str(s): {} for s in SEEDS}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            image = read(path)
            for seed, model in models.items():
                mask = model.predict(image)
                if mask.any():
                    truth = (
                        np.zeros_like(mask)
                        if group == "good"
                        else load_mask(root, group, path, mask.shape)
                    )
                    data[str(seed)][group + "/" + path.stem] = count(mask, truth)
    return data


def expected(product, truth, seed):
    def archive(stage):
        return json.loads(Path(f"normal_parts_{stage}_results.json").read_text())[
            product
        ]

    empty = {k: (n, [[0, 0]] * 3) for k, n in truth.items()}
    items = path_stage.combine(empty, archive("path_material"), seed)
    items = pair.combine(items, archive("pair_compatibility"), seed)
    items = part.combine(items, archive("part_displacement"), seed)
    items = indent.combine(items, archive("item_indent"))
    items = part.combine(items, archive("panel_displacement"), seed)
    peel = archive("item_peel")
    items = indent.combine(items, None if peel is None else peel[0])
    return edge.combine(items, archive("edge_agreement")[str(seed)])


def compare(truth, measured, seed):
    data = {}
    if truth.keys() != measured.keys():
        raise ValueError("Unexpected product set")
    for product, actual in truth.items():
        rows = expected(product, actual, seed)
        samples = measured[product][str(seed)]
        required = {
            k: [total, *opts[-1]] for k, (total, opts) in rows.items() if opts[-1][1]
        }
        if samples != required:
            errors = [
                (k, samples.get(k), required.get(k))
                for k in sorted(required.keys() | samples.keys())
                if samples.get(k) != required.get(k)
            ]
            raise ValueError(
                f"{product} seed {seed}: {len(errors)} mismatches, first {errors[:3]}"
            )
        data[product] = {
            k: (n, [[0, 0], samples.get(k, [n, 0, 0])[1:]]) for k, n in actual.items()
        }
    return summarize_rows(data.items(), ("live",))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    roots = parser.parse_args().roots
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    measured = {root.name: measure(root) for root in roots}
    truth = annotations(roots)
    for seed in SEEDS:
        print(json.dumps([seed, compare(truth, measured, seed)], allow_nan=False))
