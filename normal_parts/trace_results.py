"""Reconcile thin-part studies against per-image integrated detector counts."""

import json
from pathlib import Path

from .color_distance_results import verify_live
from .fragment_progress import summarize_products
from .logical_scan_results import summarize
from .outline_progress import verified_rows as baseline
from .paired_errors import compare
from .patch_balance_results import read
from .region_repair_results import inspect
from .repair_audit import change


def replay(
    prior,
    area,
    slender,
    curve,
    profile,
    axial,
    pivot,
    surface,
    texture,
    *,
    mode="2_0.75_3",
    narrow=True,
    confirm=True,
    global_check=True,
):
    # The stage records contain pixel counts. The integrated fit additionally
    # checks actual mask overlap and equality, so verify all decisions against it.
    for record in (slender, curve, profile, axial, pivot, surface, texture):
        inspect(prior, record)
    result = prior.copy()
    for k, (truth, hits, predicted) in prior.items():
        small = slender["images"][k][1]
        broad = small.get("7_-2")
        if (
            narrow
            and small.get("3_2", [0, 0])[1] > area / 2
            and broad
            and broad[1] > predicted
        ):
            result[k] = [truth, *broad]
            continue
        bent = curve["images"][k][1].get(mode)
        if bent:
            result[k] = [truth, *bent]
            continue
        if not predicted:
            continue
        observed = [hits, predicted]
        if (
            global_check
            and surface["images"][k][1].get("global") == observed
            and "11_0" not in texture["images"][k][1]
        ):
            result[k] = [truth, 0, 0]
        if confirm and axial["images"][k][1].get("core_1.0") == observed:
            checks = profile["images"][k][1]
            if (
                not ({"prefix_all_2", "confident_all_2"} & checks.keys())
                and "wide_1.0" not in pivot["images"][k][1]
            ):
                result[k] = [truth, 0, 0]
    return result


def compare_fits(root, products, live=None):
    slender, curve, profile, axial, pivot, texture, outline = [
        read(root / f"normal_parts_{n}.json.xz")
        for n in (
            "slender_results",
            "curved_trace_results",
            "end_profile",
            "axial_detail_results",
            "pivot_results",
            "textured_insert_results",
            "insert_outline_results",
        )
    ]
    surface = json.loads(
        (root / "normal_parts_surface_envelope_results.json").read_text()
    )
    if live is not None and products.keys() != live.keys():
        raise ValueError("Unpaired trace runs")
    changes = {}
    for seed, rows in products.items():
        prior = rows["pushpins"]
        args = (
            prior,
            outline[seed]["limits"]["shape"]["area"],
            slender[seed],
            curve,
            profile,
            axial[seed],
            pivot[seed],
            surface[seed]["pushpins"],
            texture[seed],
        )
        result = replay(*args)
        if live is not None:
            verify_live(live[seed], "repeated", result)
        controls = {}
        for name, options in (
            ("without_narrow", {"narrow": False}),
            ("without_curve", {"mode": None}),
            ("without_confirmation", {"confirm": False}),
            ("without_surface_check", {"global_check": False}),
            ("later_onset", {"mode": "2_1_3"}),
            ("thin_line", {"mode": "2_0.75_2"}),
        ):
            controls[name] = summarize(replay(*args, **options))
        changes[seed] = {"controls": controls, "total": change(prior, result)}
        rows["pushpins"] = result
    return products, changes


def verified_rows(root):
    products, _ = baseline(root)
    return compare_fits(root, products, read(root / "normal_parts_trace_live.json.xz"))


def progress(root):
    rows, changes = verified_rows(root)
    report = summarize_products(rows)
    report["changes"] = changes
    report["trays"] = compare(
        {s: p["pushpins"] for s, p in rows.items()}, "structural_anomalies"
    )
    return report


if __name__ == "__main__":
    print(json.dumps(progress(Path(".")), allow_nan=False))
