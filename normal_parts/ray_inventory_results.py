"""Audit complementary roles and replay them after the compact inventory branch."""

import argparse
import json
import math
from pathlib import Path

from .logical_scan_results import summarize
from .read_report import read_report
from .verified_pair_results import validate

METHODS = ("fixed", "shuffled", "learned")


def audit(record, old, methods=METHODS):
    n = record["count"]
    if (
        n < 2
        or record["images"].keys() != old.keys()
        or set(record["evidence"]) != set(methods)
    ):
        raise ValueError("Missing controls or images")
    for name, evidence in record["evidence"].items():
        band = evidence["band"]
        if band is not None and not 0 <= band[0] < band[1] <= 40:
            raise ValueError("Invalid distance interval")
        w = evidence["weights"]
        if (
            len(w) != 40
            or not all(0 <= v <= 1 for v in w)
            or not math.isclose(sum(w), 1, abs_tol=1e-6)
            or (name in ("fixed", "fine_fixed") and min(w) != max(w))
        ):
            raise ValueError("Invalid attention weights")
        if (
            not 0 <= evidence["target"] <= n
            or not 0 <= evidence["agreement"] <= 1
            or not math.isfinite(evidence["spread"])
        ):
            raise ValueError("Invalid role summary")
    for key, (t, maps) in record["images"].items():
        if set(maps) != set(methods):
            raise ValueError("Missing inventory result")
        for name, (count, h, p) in maps.items():
            validate([t, h, p], old[key][0])
            fit = record["evidence"][name]
            if not 0 <= count <= n or (
                p and (count == fit["target"] or fit["band"] is None)
            ):
                raise ValueError("Inconsistent role decision")


def measure(record, method, prior=None):
    rows = {}
    counts = {}
    for k, (t, maps) in record["images"].items():
        count, h, p = maps[method]
        rows[k] = [t, h, p]
        if k.startswith("good/"):
            counts[count] = counts.get(count, 0) + 1
    result = {"good_counts": counts, "standalone": summarize(rows)}
    if prior is not None:
        if prior.keys() != rows.keys():
            raise ValueError("Different compact evaluation")
        for k, r in prior.items():
            validate(r, rows[k][0])
        result["joint"] = summarize(
            {k: prior[k] if prior[k][2] else v for k, v in rows.items()}
        )
    return result


def run(root, archive):
    compact = json.loads((root / "normal_parts_set_balance_results.json").read_text())
    old = read_report(root / "normal_parts_cell_totals_results.json.xz")
    collect = archive.is_dir()
    data = (
        {s: json.loads((archive / f"{s}.json").read_text()) for s in old}
        if collect
        else json.loads(archive.read_text())
    )
    if data.keys() != old.keys() or any(
        v.keys() != old[s].keys() for s, v in data.items()
    ):
        raise ValueError("Missing seed or product")
    result = {}
    for s, products in data.items():
        result[s] = {}
        prior = {
            k: [t, *m.get("restore", [0, 0])]
            for k, (t, m) in compact[s]["images"].items()
        }
        for name, record in products.items():
            methods = (
                (*METHODS, "denser", "fine_fixed", "fine_shuffled", "refit")
                if name == "screw_bag"
                else METHODS
            )
            audit(record, old[s][name]["images"], methods)
            result[s][name] = {
                m: measure(record, m, prior if name == "screw_bag" else None)
                for m in methods
            }
    return data if collect else result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_ray_inventory_results.json"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
