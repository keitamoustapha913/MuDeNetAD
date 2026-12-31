"""Measure region replacement independently in each surface check and together."""

import argparse
import json
from pathlib import Path

from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .native_surface_results import compare as detail
from .path_palette_results import palette_rows
from .surface_choice import best
from .surface_slit_results import compare as slit

METHODS = ("slit_only", "native_only", "both")


def unpack(first, second):
    left, right = first.copy(), second.copy()
    records = left.pop("record", None), right.pop("record", None)
    if left != right:
        raise ValueError("Surface detectors used different proposals")
    scores = left["scores"]
    boxes = left["boxes"]
    if any(
        len(box) != 4
        or min(box) < 0
        or min(box[2:]) < 1
        or box[0] + box[2] > 640
        or box[1] + box[3] > 640
        for box in boxes
    ):
        raise ValueError("Invalid proposal bounds")
    if len(scores) != (len(boxes) if len(boxes) >= 2 else 0):
        raise ValueError("Missing validation scores")
    for clean, edited, total in scores:
        if (
            not 0 < total <= 4096
            or total % 16
            or not 0 <= min(clean, edited) <= max(clean, edited) <= total
        ):
            raise ValueError("Invalid edit counts")
    expected = best(scores) if scores else None
    if left["index"] != expected or any(
        (r is None) != (expected is None) for r in records
    ):
        raise ValueError("Selection does not match downstream evidence")
    return records


def compare(base, old_slit, old_native, new_slit, new_native, seed):
    # Rebuild from predictions preceding both checks. Never fill gaps from
    # a previous surface model when evaluating its replacement.
    results = []
    for s, n in (
        (old_slit, old_native),
        (new_slit, old_native),
        (old_slit, new_native),
        (new_slit, new_native),
    ):
        results.append(detail(slit(base, s, seed), n, seed))
    return {k: (t, [r[k][1][-1] for r in results]) for k, (t, _) in base.items()}


def change_rows(truth, seed):
    def archive(name):
        data = json.loads(Path(f"normal_parts_{name}_results.json").read_text())
        if data.keys() != truth.keys():
            raise ValueError("Product set changed")
        return data

    a, b = archive("change_slit"), archive("change_native")
    c, d = archive("surface_slit"), archive("native_surface")
    for p, base in palette_rows(truth, seed, archive("path_palette")):
        yield p, compare(base, c[p], d[p], *unpack(a[p], b[p]), seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    truth = annotations(parser.parse_args().roots)
    for seed in (42, 7):
        result = summarize_rows(change_rows(truth, seed), METHODS)
        for product, groups in result.items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
