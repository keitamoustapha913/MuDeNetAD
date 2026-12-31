"""Recount alternatives to the fixed surface margin on saved pixel masks."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import edge_embedding_results as previous
from . import edge_reference as ref
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .surface_coherence_results import surface_rows


def validate_files(root, profile):
    _, groups = ref.split(root)
    if set(profile) != set(groups):
        raise ValueError("Unexpected group")
    for group, paths in groups.items():
        if set(profile[group]) != {path.stem for path in paths}:
            raise ValueError("Reference image set changed")


def decisions(items, records, profile, seed, standalone=False, *, single=False):
    """Compare the same outline rules with either one network or both."""
    required = (str(seed),) if single else ref.SEEDS
    archived = (
        previous.compare(items, records[str(seed)], standalone)
        if single
        else previous.consensus_rows(items, records, seed, standalone)
    )
    limits = {s: ref.thresholds(profile, s) for s in ref.SEEDS}
    for s in ref.SEEDS:
        # The archive has every broad-window exceedance of the validation maximum.
        # Keep that floor if the regenerated peak differs by roundoff.
        stored = np.asarray(records[s]["limits"])
        np.testing.assert_allclose(limits[s]["validation"], stored, rtol=0, atol=2e-4)
        for method in ref.METHODS:
            limits[s][method] = np.maximum(limits[s][method], stored)
    out = {}
    for key, (t, masks) in archived.items():
        old, fixed = masks[0], masks[-1]
        opts = [old, fixed]
        if old[1] or any(key not in records[s]["images"] for s in required):
            opts.extend([old] * len(ref.METHODS))
        else:
            peaks = {s: records[s]["images"][key][0] for s in required}
            wide = records[str(seed)]["images"][key][1][1][1:]
            for method in ref.METHODS:
                passed = all(np.all(peaks[s] > limits[s][method]) for s in required)
                opts.append(wide if passed else old)
        out[key] = (t, opts)
    return out


def evaluate(base, records, profiles, seed, standalone=False, *, single=False):
    if base.keys() != records.keys() or base.keys() != profiles.keys():
        raise ValueError("Product set changed")
    rows = (
        (p, decisions(items, records[p], profiles[p], seed, standalone, single=single))
        for p, items in base.items()
    )
    return summarize_rows(rows, ("fixed", *ref.METHODS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    profiles = json.loads(Path("normal_parts_edge_reference_results.json").read_text())
    records = json.loads(Path("normal_parts_edge_embedding_results.json").read_text())
    for root in args.roots:
        validate_files(root, profiles[root.name])
    truth = annotations(args.roots)
    for seed in (42, 7):
        base = previous.after_search(dict(surface_rows(truth, seed)), seed)
        for single in (True, False):
            for standalone in (True, False):
                print(
                    json.dumps(
                        [
                            seed,
                            single,
                            standalone,
                            evaluate(
                                base, records, profiles, seed, standalone, single=single
                            ),
                        ]
                    )
                )
