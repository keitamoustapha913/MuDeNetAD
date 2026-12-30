"""Recount ranked proposals. Oracle choices use annotations only for diagnosis."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from . import closed_edges_results as prior
from .dense_paste_results import report
from .read_report import read_report
from .verified_pair_results import validate


def audit(record, old):
    for (peak, score), ref in zip(record["validation"], old["validation"], strict=True):
        if peak != ref["hidden"] or not 0 <= score <= 1:
            raise ValueError("Invalid normal controls")
    for group in ("stress", "images"):
        if record[group].keys() != old[group].keys():
            raise ValueError("Different image set")
        for key, (t, candidates) in record[group].items():
            truth, ref = old[group][key]
            if (
                t != truth
                or not 1 <= len(candidates) <= 10
                or candidates[0][:3] != ref["hidden"]
            ):
                raise ValueError("Different first proposal")
            last = math.inf
            for h, p, peak, score in candidates:
                validate([t, h, p], truth)
                if (
                    not p
                    or not 0 <= score <= 1
                    or not 0 <= peak <= last
                    or not math.isfinite(peak)
                ):
                    raise ValueError("Invalid candidate")
                last = peak
            if sum(c[0] for c in candidates) > t:
                raise ValueError("Double-counted intersection")


def choices(t, candidates, limits):
    for col, alternate, name, cutoff in zip(
        (2, 3), (3, 2), ("peak", "learned"), limits, strict=True
    ):
        best = max(candidates, key=lambda row: row[col])
        yield name, best[:2]
        # Hold the decision fixed while swapping the region selector.
        other = max(candidates, key=lambda row: row[alternate])
        yield name + "_gate_other_mask", other[:2] if best[col] > cutoff else (0, 0)
        yield name + "_accepted", best[:2] if best[col] > cutoff else (0, 0)
        accepted = [r for r in candidates if r[col] > cutoff]
        yield name + "_union", tuple(sum(r[i] for r in accepted) for i in (0, 1))
    for k in (3, 5, 10):
        subset = candidates[:k]
        yield f"oracle{k}", max(subset, key=lambda r: r[0] / (t + r[1]))[:2]


def measure(products, base, seed):
    data = defaultdict(lambda: defaultdict(list))
    for product, record in products.items():
        limits = tuple(map(max, zip(*record["validation"], strict=True)))
        for split in ("stress", "images"):
            for key, (t, candidates) in record[split].items():
                groups = ["stress"]
                if split == "images":
                    groups = [key.split("/")[0]]
                    row = base[product][seed][key]
                    validate(row, t)
                    if not row[2]:
                        groups.append("empty_" + groups[0])
                for name, (h, p) in choices(t, candidates, limits):
                    for group in groups:
                        data[name][group].append((t, h, p, 1))
    return {
        name: {k: report(rows, 0) for k, rows in groups.items()}
        for name, groups in data.items()
    }


def run(root, directory=None):
    old = json.loads((root / "normal_parts_spatial_response_results.json").read_text())
    data = (
        {s: json.loads((directory / f"{s}.json").read_text()) for s in old}
        if directory
        else read_report(root / "normal_parts_response_candidates_results.json.xz")
    )
    if data.keys() != old.keys() or any(
        v.keys() != old[s].keys() for s, v in data.items()
    ):
        raise ValueError("Missing seed or product")
    for seed, products in data.items():
        for product, r in products.items():
            audit(r, old[seed][product])
    if directory:
        return data
    base = prior.run(root, return_rows=True)
    return {s: measure(products, base, s) for s, products in data.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    print(
        json.dumps(
            run(Path("."), parser.parse_args().directory),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
