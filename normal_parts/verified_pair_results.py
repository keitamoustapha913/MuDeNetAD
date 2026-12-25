"""Audit decision controls and per-image counts for the pair verifier."""

import argparse
import json
import lzma
from pathlib import Path

from .logical_scan_results import summarize
from .pair_confirmation import decide
from .spare_context_check import expected

MODES = ("axis", "network", "recover", "veto", "full")


def validate(counts, truth):
    t, h, p = counts
    if not all(type(x) is int for x in counts) or t != truth or not 0 <= h <= min(t, p):
        raise ValueError("Invalid pixel counts")


def replay(rows, base):
    if rows.keys() != base.keys():
        raise ValueError("Different image set")
    reports = {m: {} for m in MODES}
    for k, row in rows.items():
        t, _, p = base[k]
        validate(row["result"], t)
        if row.keys() != {"flags", "matched", "candidate", "result"}:
            raise ValueError("Incomplete decision record")
        flags = row["flags"]
        if flags.keys() != {"normal", "valid", "ordinary", "strong"} or any(
            type(v) is not bool for v in [*flags.values(), row["matched"]]
        ):
            raise ValueError("Invalid decision flags")
        candidate = row["candidate"]
        validate(candidate, t)
        if (row["matched"] and not p) or (flags["valid"] and not flags["ordinary"]):
            raise ValueError("Impossible pair evidence")
        if candidate[2] and (
            flags["normal"] or not flags["ordinary"] or flags["valid"]
        ):
            raise ValueError("Incompatible proposal")
        for mode, output in reports.items():
            action = decide(flags, bool(p), row["matched"], bool(candidate[2]), mode)
            output[k] = {"keep": base[k], "remove": [t, 0, 0], "add": candidate}[action]
        if reports["full"][k] != row["result"]:
            raise ValueError(f"Different integrated counts at {k}")
    return reports


def collect(directory, root):
    base = expected(root)
    mobile = json.loads((root / "normal_parts_scaled_motif_results.json").read_text())
    archive = {}
    for product, pairs in base.items():
        archive[product] = {}
        for seed, previous in pairs.items():
            with lzma.open(directory / f"{product}_{seed}.xz", "rt") as stream:
                rows = json.load(stream)
            if product in mobile:
                reports = replay(rows, previous)
                archive[product][seed] = {
                    "images": rows,
                    "controls": {k: summarize(v) for k, v in reports.items()},
                }
            else:
                if rows != {k: {"result": v} for k, v in previous.items()}:
                    raise ValueError(f"Different unchanged counts at {product}/{seed}")
                archive[product][seed] = {
                    "size": len(rows),
                    "report": summarize(previous),
                }
    return archive


def verify(archive, root):
    base = expected(root)
    mobile = json.loads((root / "normal_parts_scaled_motif_results.json").read_text())
    if archive.keys() != base.keys():
        raise ValueError("Different products")
    for product, pairs in archive.items():
        if pairs.keys() != base[product].keys():
            raise ValueError("Different seeds")
        for seed, run in pairs.items():
            prior = base[product][seed]
            if product not in mobile:
                if run != {"size": len(prior), "report": summarize(prior)}:
                    raise ValueError("Different unchanged report")
                continue
            reports = replay(run["images"], prior)
            if run["controls"] != {k: summarize(v) for k, v in reports.items()}:
                raise ValueError("Different control reports")
            base[product][seed] = reports["full"]
    return base


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    archive = collect(args.directory, args.root)
    verify(archive, args.root)
    print(json.dumps(archive, separators=(",", ":"), allow_nan=False))
