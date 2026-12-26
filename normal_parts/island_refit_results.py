"""Verify fresh fits against all four policies, including every test image."""

import argparse
import json
from pathlib import Path

from .color_distance_results import baselines, verify_live
from .color_majority_results import alternatives
from .island_detail_results import compare
from .patch_balance_results import read


def verify(record, route, expected):
    if record.keys() != expected.keys():
        raise ValueError("Missing or unexpected policy")
    for mode, rows in expected.items():
        verify_live(record[mode], route, rows)


def expected_rows(root):
    colors = read(root / "normal_parts_color_distance_results.json.xz")
    gate = read(root / "normal_parts_color_mass_gate_results.json.xz")
    base = read(root / "normal_parts_island_appearance_results.json.xz")
    detail = read(root / "normal_parts_island_detail_results.json.xz")
    for s, p, route, prior, without in baselines(root):
        modes = alternatives(
            without if route == "repeated" else prior, gate[p], colors[p]["core"]
        )
        variants = compare(modes["majority"], base[s][p], detail[s].get(p))
        expected = {
            "peak": modes["peak"],
            "majority": modes["majority"],
            "island": variants["before"],
        }
        active = "images" in base[s][p]
        if active:
            expected["detail"] = variants["supported"]
        elif variants["supported"] != expected["island"]:
            raise ValueError("Inactive detail changed a prediction")
        yield s, p, route, expected


def run(root, archive, detail=None):
    if archive.is_dir() and not detail:
        raise ValueError("Supply the active detail fit directory")
    records = {} if archive.is_dir() else read(archive)
    seen = {}
    for s, p, route, expected in expected_rows(root):
        if archive.is_dir():
            record = read(archive / f"{p}-{s}.json.xz")
            if "detail" in expected:
                record["detail"] = read(detail / p / f"{s}.json.xz")
            records.setdefault(s, {})[p] = record
        verify(records[s][p], route, expected)
        seen.setdefault(s, {})[p] = len(expected["island"])
    if records.keys() != seen.keys() or any(
        records[s].keys() != v.keys() for s, v in seen.items()
    ):
        raise ValueError("Unexpected product or seed")
    return records if archive.is_dir() else seen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        type=Path,
        nargs="?",
        default=Path("normal_parts_island_refit_results.json.xz"),
    )
    parser.add_argument("--detail", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path("."), args.archive, args.detail),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
