"""Measure standalone surface coverage and additions to existing predictions."""

import argparse
import json
from pathlib import Path

import numpy as np

from .edge_search import MODES
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .shared_edges_results import METHODS, compare
from .surface_coherence_results import surface_rows


def validate_areas(records, reference):
    if records.keys() != reference.keys():
        raise ValueError("Missing or unexpected products")
    for p, r in records.items():
        areas = r["areas"]
        if (
            set(r["records"]) != set(MODES)
            or set(areas) != set(MODES)
            or [areas[k] for k in MODES]
            != [*reference[p]["areas"], reference[p]["size"]]
            or areas["matched"] != areas["current"]
        ):
            raise ValueError("Search area changed")


def report(base, records, seed, standalone=False):
    for mode in MODES:
        rows = (
            (
                p,
                compare(
                    items, records[p]["records"][mode], seed, standalone=standalone
                ),
            )
            for p, items in base.items()
        )
        yield mode, summarize_rows(rows, METHODS)


def verify(reference, repeat, truth):
    """Check all calibration and proposal counts, including rejected proposals."""
    if reference.keys() != repeat.keys() or reference.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, item in reference.items():
        if item["areas"] != repeat[p]["areas"]:
            raise ValueError("Region sizes changed")
        base = {k: (n, [[0, 0]]) for k, n in truth[p].items()}
        for mode in MODES:
            original = item["records"][mode]
            new = repeat[p]["records"][mode]
            for seed in ("42", "7"):
                if compare(base, original, seed) != compare(base, new, seed):
                    raise ValueError("Decision counts changed")
                a, b = original[seed], new[seed]
                np.testing.assert_allclose(a["limits"], b["limits"], atol=1e-4, rtol=0)
                if a["images"].keys() != b["images"].keys():
                    raise ValueError("Proposal identities changed")
                for key, (t, items) in a["images"].items():
                    total, other = b["images"][key]
                    if t != total:
                        raise ValueError("Reference area changed")
                    for (i, j, v, m), (u, w, z, n) in zip(items, other, strict=True):
                        if (i, j, m) != (u, w, n) or abs(v - z) > 1e-4:
                            raise ValueError("Candidate evidence changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--adapt", action="store_true")
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    suffix = "adjusted" if args.adapt else "results"
    data = json.loads(Path(f"normal_parts_edge_search_{suffix}.json").read_text())
    validate_areas(
        data, json.loads(Path("normal_parts_rare_surface_results.json").read_text())
    )
    if args.verify:
        verify(data, json.loads(args.verify.read_text()), truth)
    for seed in (42, 7):
        base = dict(surface_rows(truth, seed))
        for standalone in (True, False):
            for mode, results in report(base, data, seed, standalone):
                print(json.dumps([seed, standalone, mode, results]))
