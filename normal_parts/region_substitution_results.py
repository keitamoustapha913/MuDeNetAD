"""Replay learned compartment proposals only on previously empty images."""

import argparse
import json
import lzma
from pathlib import Path

from .logical_scan_results import summarize
from .partition_context_results import baseline, partition_rows
from .verified_pair_results import validate

BAGS = ("network", "mean", "joint", "either")
COVERAGE = (
    "shared",
    "individual",
    "ratio",
    "combined",
    "excess",
    "shortage",
    "peak",
    "local",
    "selective",
    "supported",
)


def replay(base, record, modes):
    proposals = {m: {} for m in modes}
    for key, results in record["images"].items():
        if key not in base or not results:
            raise ValueError("Unexpected image")
        for mode, counts in results.items():
            validate(counts, base[key][0])
            if not counts[2]:
                raise ValueError("Expected sparse positive proposals")
            proposals[mode][key] = counts
    controls = {}
    for mode, pred in proposals.items():
        changes = {k: v for k, v in pred.items() if not base[k][2]}
        controls[mode] = {
            "alarms": len(pred),
            "clean": sum(k.startswith("good/") for k in pred),
            "changes": changes,
            "report": summarize(base | changes),
        }
    return controls


def previous(root):
    base = baseline(root)
    archive = json.loads(
        (root / "normal_parts_partition_context_results.json").read_text()
    )
    return {
        name: {
            seed: partition_rows(archive[name][seed], rows)
            for seed, rows in pairs.items()
        }
        for name, pairs in base.items()
    }


def verify_live(root, name, seed, live):
    data = json.loads(
        (root / "normal_parts_region_substitution_results.json").read_text()
    )[name][seed]
    rows = previous(root)[name][seed]
    if data is not None:
        selected = data["coverage"]["controls"]["supported"]
        for key, counts in selected["changes"].items():
            validate(counts, rows[key][0])
            if rows[key][2]:
                raise ValueError("Overwriting previous detection")
            rows[key] = counts
        if summarize(rows) != selected["report"]:
            raise ValueError("Different archived report")
    if live != {"active": data is not None, "images": rows}:
        raise ValueError("Different assembled predictions")


def collect(directory, root):
    base = previous(root)
    result = {}
    for name, pairs in base.items():
        result[name] = {}
        for seed, rows in pairs.items():

            def load(kind, name=name, seed=seed):
                with lzma.open(directory / f"{kind}_{name}_{seed}.xz", "rt") as f:
                    return json.load(f)

            record = load("coverage")
            if record is None:
                result[name][seed] = None
                continue
            studies = {
                "coverage": record,
                "patch": load("patch"),
                "color": load("color"),
            }
            result[name][seed] = {
                k: {
                    "limits": r["limits"],
                    "controls": replay(rows, r, COVERAGE if k == "coverage" else BAGS),
                }
                for k, r in studies.items()
            }
    return result


def summarize_study(result, base):
    """Report the chosen path for every product, including abstentions."""
    reports = {}
    if result.keys() != base.keys():
        raise ValueError("Incomplete product coverage")
    for name, pairs in base.items():
        reports[name] = {}
        if result[name].keys() != pairs.keys():
            raise ValueError("Incomplete seed coverage")
        for seed, rows in pairs.items():
            study = result[name][seed]
            if study is not None:
                rule = study["coverage"]["controls"]["supported"]
                rows = rows | rule["changes"]
                if summarize(rows) != rule["report"]:
                    raise ValueError("Inconsistent fallback counts")
            reports[name][seed] = {"images": len(rows), "metrics": summarize(rows)}
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    args = parser.parse_args()
    if args.directory is None:
        data = json.loads(
            Path("normal_parts_region_substitution_results.json").read_text()
        )
        reports = summarize_study(data, previous(Path(".")))
    else:
        reports = collect(args.directory, Path("."))
    print(json.dumps(reports, separators=(",", ":"), allow_nan=False))
