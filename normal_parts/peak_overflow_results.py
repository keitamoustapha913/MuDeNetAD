"""Recount overflow variants while preserving unaffected detector outputs."""

import argparse
import json
from pathlib import Path

from .exposure_results import audit
from .landmark_contrast_results import metrics
from .peak_capacity import can_share
from .slot_density_results import replace
from .verified_pair_results import validate

METHODS = ("original", "vacant", "extra", "longer", "short_net", "nearest", "learned")


SURFACE = (*METHODS, "surface", "resized")


def replay(record, old, prior, methods=METHODS):
    expected = {k: v for k, v in old["images"].items() if v[2]}
    if record.keys() != expected.keys():
        raise ValueError("Different extra alarm keys")
    rows = {m: prior.copy() for m in methods}
    for key, (t, added, missing, extra, marked, variants) in record.items():
        _, ids, count, previous = expected[key]
        if (
            set(variants) != set(methods)
            or variants["original"] != previous["learned"]
            or [t, *variants["original"]] != prior[key]
        ):
            raise ValueError("Earlier mask mismatch")
        if (
            any(type(i) is not int or i < 0 for i in [added, missing, extra, marked])
            or extra - missing != count - len(ids) + added
            or marked < extra
            or (not added and variants["longer"] != variants["original"])
        ):
            raise ValueError("Inconsistent assignments")
        for mode, (h, p) in variants.items():
            validate([t, h, p], prior[key][0])
            if not p and mode != "vacant":
                raise ValueError("Lost extra alarm")
            rows[mode][key] = [t, h, p]
        for small, large in [
            ("extra", "original"),
            ("vacant", "original"),
            ("original", "short_net"),
            ("longer", "nearest"),
            ("longer", "learned"),
        ]:
            h, p = variants[small]
            i, q = variants[large]
            if h > i or p - h > q - i:
                raise ValueError("Inconsistent mask union")
    return rows


def run(root, archive, *, return_rows=False):
    def load(name):
        return json.loads((root / f"normal_parts_{name}_results.json").read_text())

    base = load("ray_inventory")
    context = load("ray_context")
    old = load("landmark_contrast")
    exposure = load("exposure")
    density = load("slot_density")
    data = (
        {s: json.loads((archive / f"{s}.json").read_text()) for s in base}
        if archive.is_dir()
        else json.loads(archive.read_text())
    )
    if data.keys() != base.keys() or any(
        data[s].keys() != b.keys() for s, b in base.items()
    ):
        raise ValueError("Incomplete evaluation")
    methods = (
        SURFACE
        if any(
            "surface" in entry[-1]
            for products in data.values()
            for record in products.values()
            for entry in record.values()
        )
        else METHODS
    )
    if methods == SURFACE:
        capacity = load("peak_capacity")
        if capacity.keys() != base.keys() or any(
            capacity[s].keys() != b.keys()
            or any(type(v) is not int or v < 1 for v in capacity[s].values())
            for s, b in base.items()
        ):
            raise ValueError("Missing or invalid normal disk measurements")
    out = {}
    for s, products in base.items():
        out[s] = {}
        total = {m: {} for m in methods}
        if methods == SURFACE:
            total["adaptive"] = {}
        for p, b in products.items():
            _, earlier = audit(exposure[s][p], b, context[s][p], old[s][p])
            prior = replace(
                density[s][p], earlier["augmented_joint"], context[s][p], b["count"]
            )["learned"]
            rows = replay(data[s][p], density[s][p], prior, methods)
            if methods == SURFACE:
                areas = density[s][p]["areas"].get("learned", [])
                shared = can_share(areas, capacity[s][p])
                rows["adaptive"] = rows["surface" if shared else "learned"]
            out[s][p] = (
                rows["adaptive"]
                if return_rows
                else {m: metrics(r) for m, r in rows.items()}
            )
            for mode, r in rows.items():
                total[mode].update({(p, k): v for k, v in r.items()})
        if not return_rows:
            out[s]["overall"] = {m: metrics(r) for m, r in total.items()}
    return data if archive.is_dir() else out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_peak_overflow_results.json"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
