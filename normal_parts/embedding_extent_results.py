"""Recount sparse additions from local distribution experiments."""

import argparse
import json
import lzma
from pathlib import Path

from .logical_scan_results import summarize
from .region_substitution_results import previous, summarize_study
from .verified_pair_results import validate

MODES = ("color", "texture", "input", "random", "neural")


def baseline(root):
    data = previous(root)
    records = json.loads(
        (root / "normal_parts_region_substitution_results.json").read_text()
    )
    summarize_study(records, data)
    for name, pairs in data.items():
        for seed, rows in pairs.items():
            study = records[name][seed]
            if study is not None:
                rows.update(study["coverage"]["controls"]["supported"]["changes"])
    return data


def compact(record, base, first=False):
    if record["images"].keys() != base.keys():
        raise ValueError("Incomplete test split")
    changes = {}
    alarms = {}
    for key, row in record["images"].items():
        if first:
            row = row[1]
        for mode, counts in row.items():
            validate(counts, base[key][0])
            if not counts[2]:
                raise ValueError("Empty proposal")
            alarms[mode] = alarms.get(mode, 0) + 1
            if not base[key][2]:
                changes.setdefault(key, {})[mode] = counts[1:]
    return {"limits": record["limits"], "alarms": alarms, "changes": changes}


def restore(base, record, mode):
    rows = base.copy()
    for key, options in record["changes"].items():
        if base[key][2]:
            raise ValueError("Prior detection must be retained")
        if mode in options:
            row = [base[key][0], *options[mode]]
            validate(row, base[key][0])
            rows[key] = row
    return rows


def combine(base, controls, large="input"):
    small = restore(base, controls["texture"], "all_0_0.55")
    broad = restore(base, controls[large], "all_peak_0.35")
    return {k: v if v[2] else broad[k] for k, v in small.items()}


def assemble(base, observed):
    if observed.keys() != base.keys():
        raise ValueError("Missing mask counts")
    for key, counts in observed.items():
        validate(counts, base[key][0])
    changes = {k: v for k, v in observed.items() if not base[k][2] and v[2]}
    return {"changes": changes, "report": summarize(base | changes)}


def collect(directory, root):
    def load(stem):
        with lzma.open(directory / (stem + ".xz")) as f:
            return json.load(f)

    result = {}
    for product, pairs in baseline(root).items():
        result[product] = {}
        for seed, rows in pairs.items():
            stem = product + "_" + seed
            independent = load(stem)
            if independent is None:
                result[product][seed] = None
                continue
            records = {m: load(f"extent_{m}_{stem}") for m in MODES}
            checks = {m: compact(r, rows) for m, r in records.items()}
            for k, counts in independent.items():
                expected = (
                    records["texture"]["images"][k].get("all_0_0.55")
                    or records["input"]["images"][k].get("all_peak_0.35")
                    or [rows[k][0], 0, 0]
                )
                if expected != counts:
                    raise ValueError(f"Different branch prediction on {k}")
            selected = assemble(rows, independent)
            if combine(rows, checks) != rows | selected["changes"]:
                raise ValueError("Incorrect fallback replay")
            initial = {}
            for m in ("color", "texture", "neural"):
                first = compact(load(f"initial_{m}_{stem}"), rows, True)
                if first["limits"] != checks[m]["limits"]["held"]:
                    raise ValueError("Calibration mismatch")
                initial[m] = first
            result[product][seed] = {
                "initial": initial,
                "controls": checks,
                "selected": selected,
                "merge": assemble(rows, load("merge_" + stem)),
                "pooled": assemble(rows, load("pooled_" + stem)),
            }
    return result


def summary(root):
    data = json.loads((root / "normal_parts_embedding_extent_results.json").read_text())
    reports = {}
    for product, pairs in baseline(root).items():
        reports[product] = {}
        for seed, rows in pairs.items():
            study = data[product][seed]
            if study is not None:
                rows = combine(rows, study["controls"])
                if summarize(rows) != study["selected"]["report"]:
                    raise ValueError("Archived metric mismatch")
            reports[product][seed] = {"images": len(rows), "metrics": summarize(rows)}
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    args = parser.parse_args()
    root = Path(".")
    output = summary(root) if args.directory is None else collect(args.directory, root)
    print(json.dumps(output, separators=(",", ":"), allow_nan=False))
