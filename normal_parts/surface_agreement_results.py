"""Audit whether combining evidence before choosing a location helps."""

import argparse
import json
import math
from pathlib import Path

from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .surface_indent_results import METHODS as EARLIER
from .surface_indent_results import surface_rows

FIELDS = ("neural", "texture", "minimum")
CONTROLS = tuple(
    f"{field}_{cal}_{width}"
    for field in FIELDS
    for cal in ("global", "local")
    for width in ("tight", "wide")
)
METHODS = CONTROLS + ("relocate", "extend", "replace")


def check_peaks(peaks):
    if len(peaks) != 6 or any(
        len(row) != 3 or not all(map(math.isfinite, row)) for row in peaks
    ):
        raise ValueError("Invalid surface peaks")


def compare(base, record):
    rows = {key: (t, [m[-1]] * (1 + len(METHODS))) for key, (t, m) in base.items()}
    for key, (_, old) in base.items():
        rows[key][1][-1] = old[1 + EARLIER.index("plain_texture_tight")]
    if record is None:
        return rows
    limits = record["limits"]
    check_peaks(limits)
    if not record["images"].keys() <= base.keys():
        raise ValueError("Unknown surface image")
    for key, (total, peaks, options) in record["images"].items():
        t, masks = rows[key]
        old = base[key][1]
        check_peaks(peaks)
        if total != t or len(options) != 6 or not any(options):
            raise ValueError("Invalid surface observations")
        for i, pair in enumerate(options):
            above = any(v > bound for v, bound in zip(peaks[i], limits[i], strict=True))
            if above != (pair is not None):
                raise ValueError("Peak and proposal disagree")
            if pair is None:
                continue
            if len(pair) != 2:
                raise ValueError("Missing surface outline")
            h0 = a0 = 0
            for w, (h, a) in enumerate(pair):
                if (
                    type(h) is not int
                    or type(a) is not int
                    or not 0 <= h <= min(t, a)
                    or a > 640**2
                    or not 0 <= h - h0 <= a - a0
                ):
                    raise ValueError("Invalid surface counts")
                h0, a0 = h, a
                if not old[0][1] and a:
                    masks[1 + 2 * i + w] = [h, a]
        proposal = masks[1 + CONTROLS.index("texture_global_tight")]
        if old[1 + EARLIER.index("paired")][1]:
            masks[-3] = proposal
        masks[-2] = masks[-3] if masks[-3][1] else proposal
        if not old[0][1] and options[2] and options[2][0][1]:
            masks[-1] = options[2][0]
    return rows


def agreement_rows(truth, seed, records):
    prior = [
        json.loads(Path(f"normal_parts_surface_indent_{stage}.json").read_text())
        for stage in ("plain", "results", "partners")
    ]
    if truth.keys() != records.keys():
        raise ValueError("Product set changed")
    for product, base in surface_rows(truth, seed, *prior):
        if (records[product] is None) != (prior[0][product] is None):
            raise ValueError("Material eligibility changed")
        yield product, compare(base, records[product])


def report(truth, seed, records):
    return summarize_rows(agreement_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--centered", action="store_true")
    args = parser.parse_args()
    stage = "centered" if args.centered else "agreement"
    truth = annotations(args.roots)
    for seed in (42, 7):
        archive = json.loads(
            Path(f"normal_parts_surface_{stage}_{seed}.json").read_text()
        )
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
