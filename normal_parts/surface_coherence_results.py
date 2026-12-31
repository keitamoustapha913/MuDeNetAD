"""Recount surface candidates only where the previous prediction was empty."""

import argparse
import json
from pathlib import Path

from .material_regions_results import summarize_rows
from .mobile_ridge_results import extend
from .multi_vacancy_results import annotations
from .surface_coherence import accepts
from .texture_supports_results import texture_rows

METHODS = ("broad", "local", "guarded", "tight", "wide")


def compare(base, gray, color, seed):
    if (gray is None) != (color is None):
        raise ValueError("Surface selection changed")
    if gray is None:
        return {k: (t, [m[-1]] * (len(METHODS) + 1)) for k, (t, m) in base.items()}
    for record in (gray, color):
        if set(record) != {"42", "7"}:
            raise ValueError("Missing surface run")
    run = gray[str(seed)]
    broad = extend(base, run)
    local = extend(base, color[str(seed)])
    rows = {}
    for k, (t, (prior, narrow, wide)) in broad.items():
        _, small, large = local[k][1]
        proposal = run["images"].get(k)
        accepted = proposal is not None and accepts(proposal[0], run["limit"])
        rows[k] = (
            t,
            [
                prior,
                wide,
                large,
                wide if accepted else prior,
                narrow if accepted else small,
                wide if accepted else large,
            ],
        )
    return rows


def surface_rows(truth, seed):
    def archive(name):
        records = json.loads(Path("normal_parts_" + name + "_results.json").read_text())
        if records.keys() != truth.keys():
            raise ValueError("Product set changed")
        return records

    gray = archive("surface_coherence")
    color = archive("surface_chromatic")
    for p, base in texture_rows(truth, seed, archive("texture_supports")):
        yield p, compare(base, gray[p], color[p], seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    truth = annotations(parser.parse_args().roots)
    for seed in (42, 7):
        result = summarize_rows(surface_rows(truth, seed), METHODS)
        for product, groups in result.items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
