"""Compare geometric and neural completion on similar-sized prior detections."""

import argparse
import json
from pathlib import Path

from .material_regions_results import summarize_rows
from .mobile_novelty_results import novelty_rows
from .multi_vacancy_results import annotations

METHODS = ("outline", "neural", "relaxed", "preserve_holes", "dim")


def extend(base, record, support):
    rows = {key: (t, [masks[-1]] * 6) for key, (t, masks) in base.items()}
    if record is None:
        if support is not None:
            raise ValueError("Missing completion records")
        return rows
    if record["examples"] < 1 or record["images"].keys() != support["images"].keys():
        raise ValueError("Changed support candidates")
    for key, (brightness, hole, options) in record["images"].items():
        t, masks = rows[key]
        _, _, truth, (core, wide) = support["images"][key]
        if (
            not 0 <= brightness <= 255
            or truth != t
            or type(hole) != bool
            or len(options) != 3
            or options[0] != wide
        ):
            raise ValueError("Invalid completion reference")
        for (h, a), (k, b) in zip([core, core, options[1]], options, strict=True):
            if (
                type(k) != int
                or type(b) != int
                or not 0 <= k <= min(t, b)
                or not 0 <= k - h <= b - a
            ):
                raise ValueError("Invalid expansion")
        if 0.8 * core[1] <= masks[0][1] <= 1.25 * core[1]:
            masks[1:5] = [*options, masks[0] if hole else options[-1]]
            if not hole and brightness < support["level"]:
                masks[5] = options[1]
    return rows


def expand_rows(truth, seed, records):
    prior = json.loads(Path("normal_parts_mobile_novelty_results.json").read_text())
    support = json.loads(Path("normal_parts_mobile_support_results.json").read_text())[
        str(seed)
    ]
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in novelty_rows(truth, seed, prior):
        record = records[p]
        yield p, extend(base, None if record is None else record[str(seed)], support[p])


def report(truth, seed, records):
    return summarize_rows(expand_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(Path("normal_parts_mobile_expand_results.json").read_text())
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
