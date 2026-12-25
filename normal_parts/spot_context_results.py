"""Recount component spot proposals only where the previous mask was empty."""

import argparse
import json
from pathlib import Path

from . import edge_presence_results as prior
from .logical_scan_results import summarize
from .spot_context import MODES
from .verified_pair_results import validate


def audit(rows, study):
    if rows.keys() != study["images"].keys():
        raise ValueError("Incomplete spot study")
    changes = {k: {} for k in MODES + ("color", "disk", "padded")}
    for key, (t, masks) in study["images"].items():
        validate(rows[key], t)
        for method, counts in masks.items():
            validate(counts, t)
            if method not in changes or not counts[2]:
                raise ValueError("Invalid spot proposal")
            if not rows[key][2]:
                changes[method][key] = counts
        if set(masks) & {"relative", "ratio", "color", "padded"}:
            if not {"color", "padded", "disk"} <= masks.keys() or not (
                {"relative", "ratio"} & masks.keys()
            ):
                raise ValueError("Incomplete spot controls")

            def parts(name, masks=masks):
                _, h, p = masks.get(name, [0, 0, 0])
                return h, p - h

            for a, b, c, p, d in zip(
                *(
                    parts(name)
                    for name in ("relative", "ratio", "color", "padded", "disk")
                ),
                strict=True,
            ):
                if not max(a, b) <= c <= min(a + b, p, d):
                    raise ValueError("Invalid spot mask union")
    return {
        k: {"changes": diff, "metrics": summarize(rows | diff)}
        for k, diff in changes.items()
    }


EXTRA = ("11", "19")


def standalone(rows, study):
    """Report the spot branch alone without borrowing another seed's decisions."""
    # Only the annotation areas are shared between the different fits.
    empty = {k: [t, 0, 0] for k, (t, _, _) in rows.items()}
    audit(empty, study)
    result = {}
    for mode in (*MODES, "color"):
        hits = []
        missed = []
        clean = []
        for key, (_, masks) in study["images"].items():
            if mode not in masks:
                continue
            if key.startswith("good/"):
                clean.append(key)
            elif key.startswith("structural_anomalies/"):
                (hits if masks[mode][1] else missed).append(key)
        result[mode] = {"hits": hits, "disjoint": missed, "clean": clean}
    return result


def run(root, directory=None, *, return_rows=False):
    rows = prior.run(root, return_rows=True)
    routes = json.loads((root / "normal_parts_logical_scan_results.json").read_text())
    archive = (
        {}
        if directory
        else json.loads((root / "normal_parts_spot_context_results.json").read_text())
    )
    report = {}
    comparisons = {}
    for product, pairs in rows.items():
        report[product] = {}
        for seed, images in pairs.items():
            if routes[product][seed]["route"] == "regions":
                if directory:
                    archive.setdefault(product, {})[seed] = json.loads(
                        (directory / f"{seed}.json").read_text()
                    )
                controls = audit(images, archive[product][seed])
                comparisons.setdefault(product, {})[seed] = {
                    "prior": summarize(images),
                    **controls,
                }
                images.update(controls["color"]["changes"])
            report[product][seed] = summarize(images)
    if return_rows:
        return rows
    branch = {}
    for product in comparisons:
        pairs = archive[product]
        if directory:
            for seed in EXTRA:
                pairs[seed] = json.loads((directory / f"{seed}.json").read_text())
        if set(pairs) != set(rows[product]) | set(EXTRA):
            raise ValueError("Incomplete spot refits")
        branch[product] = {
            seed: standalone(rows[product]["42"], study)
            for seed, study in pairs.items()
        }
    return (
        archive
        if directory
        else {"products": report, "regions": comparisons, "standalone": branch}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path("."), args.directory), allow_nan=False, separators=(",", ":")
        )
    )
