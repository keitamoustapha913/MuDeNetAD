"""Replay the downstream stages with one early mixture decision and no late fallback."""

import argparse
import json
from pathlib import Path

from . import mixture_depletion_results as baseline
from . import remaining_regions_results as remaining
from .material_regions_results import region_rows, summarize_rows
from .multi_vacancy_results import annotations
from .pose_shortfall import SEEDS
from .scene_extent_results import mixture_source

METHODS = ("network", "low", "joint")


def read(name):
    return json.loads(Path(f"normal_parts_{name}_results.json").read_text())


def replace(items, record, index):
    tests = {} if record is None else record
    if not tests.keys() <= items.keys():
        raise ValueError("Unexpected mixture candidates")
    rows = {}
    for key, (total, opts) in items.items():
        prev = opts[-1]
        new = prev
        if key in tests:
            counts = tests[key]
            if len(counts) != 3:
                raise ValueError("Missing controls")
            for n, h, a in counts:
                if n != total or not 0 <= h <= min(n, a) or not a <= 640**2:
                    raise ValueError("Invalid counts")
            _, h, a = counts[-1]
            if any(h > hit or a - h > size - hit for _, hit, size in counts[:2]):
                raise ValueError("Joint pixels outside control")
            if not prev[1]:
                new = counts[index][1:]
        rows[key] = (total, [prev, new])
    return rows


def replay(truth, seed, records, index):
    def source(annotations, start):
        regions = read("material_regions")[str(start)]
        if records.keys() != annotations.keys() or start != seed:
            raise ValueError("Changed inputs")
        for p, items in region_rows(annotations, start, regions):
            if (regions[p] is None) != (records[p] is None):
                raise ValueError("Changed eligibility")
            yield p, replace(items, records[p], index)

    token = mixture_source.set(source) if index is not None else None
    try:
        extra = read("remaining_regions")
        rows = remaining.previous.product_rows(truth, read("rough_refinement"), seed)
        return {p: remaining.compare(items, extra[p]) for p, items in rows}
    finally:
        if token is not None:
            mixture_source.reset(token)


def report(truth, seed, records):
    old = replay(truth, seed, records, None)
    original = read("region_mixture")[str(seed)]
    late = read("mixture_depletion")[str(seed)]
    trials = [replay(truth, seed, records, i) for i in range(3)]
    result = {}
    for p, items in old.items():
        base = baseline.compare(items, original[p], late[p])
        result[p] = {
            k: (n, [v[-1]] + [t[p][k][1][-1] for t in trials])
            for k, (n, v) in base.items()
        }
    changed = {
        p: [sum(v[i] != v[0] for _, v in items.values()) for i in range(1, 4)]
        for p, items in result.items()
    }
    return changed, summarize_rows(result.items(), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    truth = annotations(parser.parse_args().roots)
    records = read("mixture_shortage")
    for seed in SEEDS:
        print(json.dumps([seed, *report(truth, seed, records[str(seed)])]), flush=True)
