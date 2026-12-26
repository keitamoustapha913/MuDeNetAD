"""Audit the shared procedure across all five products using fresh stage fits."""

import argparse
import json
from pathlib import Path

from .color_distance_results import verify_live
from .inventory_texture_results import compare as moving
from .logical_scan_results import summarize
from .masked_outline_results import run as outlines
from .material_neighbors_results import compare as material
from .paired_novelty_results import compare as linked
from .patch_balance_results import read

STAGES = {
    "mobile": ("inventory_texture", moving, "fallback_neural_0"),
    "material": ("material_pixel", material, "fallback_predicted_3_0.25"),
    "context": ("novelty_support", linked, "fallback_any_0.5"),
}


def coverage(base, records, routes):
    if records.keys() != base.keys():
        raise ValueError("Changed training seeds")
    for seed, products in base.items():
        expected = {p for p, (route, _) in products.items() if route in routes}
        if records[seed].keys() != expected or any(
            v is None for v in records[seed].values()
        ):
            raise ValueError("Changed route coverage")


def run(root, archive, *, return_rows=False):
    base = outlines(
        root,
        root / "normal_parts_masked_outline_results.json.xz",
        "larger_extended",
        return_rows=True,
    )
    for route, (name, compare, policy) in STAGES.items():
        records = read(root / f"normal_parts_{name}_results.json.xz")
        coverage(base, records, {route})
        for seed, products in records.items():
            for product, record in products.items():
                rows = base[seed][product][1]
                base[seed][product] = (route, compare(rows, record)[policy])
    if archive.is_dir():
        live = {
            s: {
                p: read(archive / p / f"{s}.json.xz")
                for p, (route, _) in ps.items()
                if route in {"context", "repeated"}
            }
            for s, ps in base.items()
        }
    else:
        live = read(archive)
    coverage(base, live, {"context", "repeated"})
    checks = {"context": live, "repeated": live}
    for route, name in (("mobile", "texture"), ("material", "neighbors")):
        checks[route] = read(root / f"normal_parts_{name}_live.json.xz")
        coverage(base, checks[route], {route})
    results = {}
    for seed, products in base.items():
        pooled = {}
        results[seed] = {}
        for product, (route, rows) in products.items():
            verify_live(checks[route][seed][product], route, rows)
            results[seed][product] = summarize(rows)
            pooled.update(
                {k.replace("/", f"/{product}/", 1): v for k, v in rows.items()}
            )
        results[seed]["overall"] = summarize(pooled)
    if return_rows:
        return base
    return live if archive.is_dir() else results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        type=Path,
        nargs="?",
        default=Path("normal_parts_component_live.json.xz"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
