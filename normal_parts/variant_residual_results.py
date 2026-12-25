"""Audit the variant-conditioned masks and compare priorities on all splits."""

import argparse
import json
import math
from pathlib import Path

from .logical_scan_results import summarize
from .patch_balance_results import compare, read
from .patch_compatibility_results import references
from .variant_residual import prefer
from .verified_pair_results import validate

FITS = ("pooled", "grouped")


def options(prior, record):
    out = {
        m: prior.copy()
        for m in ("wide_first", "tight_first", "wide_last", "tight_last")
    }
    if record is None:
        return out
    if (
        not math.isfinite(record["limit"])
        or record["limit"] < 0
        or record["images"].keys() != prior.keys()
    ):
        raise ValueError("Invalid variant calibration or coverage")
    for k, (t, maps) in record["images"].items():
        validate(prior[k], t)
        if not maps.keys() <= {"wide", "tight"}:
            raise ValueError("Unknown extent")
        h, p = maps.get("wide", (0, 0))
        a, b = maps.get("tight", (0, 0))
        if not 0 <= h - a <= p - b:
            raise ValueError("Tight region outside wide prediction")
        for extent, pair in maps.items():
            validate([t, *pair], t)
            if not pair[1]:
                raise ValueError("Empty proposal")
            out[extent + "_first"][k] = [t, *pair]
            if not prior[k][2]:
                out[extent + "_last"][k] = [t, *pair]
    return out


def arbitrate(original, prior, record, ratio):
    result = prior.copy()
    if record is not None:
        for k, (t, maps) in record["images"].items():
            h, p = maps.get("wide", (0, 0))
            if prefer(original[k][2], p, ratio):
                result[k] = [t, h, p]
    return result


def verify_live(record, expected, support, active, route):
    if (
        record["route"] != route
        or record["support"] != support
        or record["active"] is not active
    ):
        raise ValueError("Different routing in integrated fit")
    if record["images"] != expected:
        keys = record["images"].keys() | expected.keys()
        changed = sorted(k for k in keys if record["images"].get(k) != expected.get(k))
        raise ValueError(f"{len(changed)} changed photographs: {changed[:5]}")


def run(root, archive, live=None):
    base = references(root)
    routes = json.loads((root / "normal_parts_body_refit_results.json").read_text())
    control = read(root / "normal_parts_patch_compatibility_results.json.xz")
    patch = read(root / "normal_parts_patch_balance_results.json.xz")
    data = (
        {
            s: {
                p: {
                    **{m: read(archive / f"{s}-{p}-{m}.json.xz") for m in FITS},
                    "evidence": json.loads(
                        (archive / f"{s}-{p}-support.json").read_text()
                    ),
                }
                for p in products
            }
            for s, products in base.items()
        }
        if archive.is_dir()
        else read(archive)
    )
    if base.keys() != data.keys() or any(
        base[s].keys() != data[s].keys() for s in base
    ):
        raise ValueError("Incomplete fits")
    reports = {}
    for s, products in base.items():
        reports[s] = {}
        total = {}
        for p, original in products.items():
            prior = compare(original, control[s][p]["local"], patch[s][p])["stable"]
            fits = data[s][p].copy()
            evidence = fits.pop("evidence")
            support = evidence["support"]
            sizes = evidence["counts"]
            if (
                not sizes
                or any(type(n) is not int or n < 8 for n in sizes)
                or type(support) is not int
                or not 0 <= support <= 4096
                or (len(sizes) == 1 and support)
            ):
                raise ValueError("Invalid normal group evidence")
            if set(fits) != set(FITS) or (fits["pooled"] is None) != (
                fits["grouped"] is None
            ):
                raise ValueError("Missing comparison")
            if fits["pooled"] is not None and (
                fits["pooled"]["groups"] != 1
                or fits["grouped"]["groups"] != len(sizes)
                or len(sizes) < 2
            ):
                raise ValueError("Different grouping policy")
            variants = {"before": prior}
            for m, record in fits.items():
                variants.update(
                    {m + "_" + k: v for k, v in options(prior, record).items()}
                )
                for ratio in (0, 1 / 3, 0.5, 2 / 3, 0.75, 1, 1.5, 2, 3):
                    variants[f"{m}_{ratio:.3f}"] = arbitrate(
                        original, prior, record if support else None, ratio
                    )
            if live is not None:
                actual = (
                    json.loads((live / f"{s}-{p}.json").read_text())
                    if live.is_dir()
                    else read(live)[s][p]
                )
                verify_live(
                    actual,
                    variants["grouped_0.500"],
                    support,
                    bool(support and fits["grouped"] is not None),
                    routes[s][p]["route"],
                )
            reports[s][p] = {m: summarize(rows) for m, rows in variants.items()}
            for m, rows in variants.items():
                total.setdefault(m, {}).update(
                    {k.replace("/", f"/{p}/", 1): v for k, v in rows.items()}
                )
        reports[s]["overall"] = {m: summarize(rows) for m, rows in total.items()}
    return data if archive.is_dir() else reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_variant_residual_results.json.xz"),
    )
    parser.add_argument("--live", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path("."), args.archive, args.live),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
