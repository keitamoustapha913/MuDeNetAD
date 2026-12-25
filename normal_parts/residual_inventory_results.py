"""Verify the mobile scan controls and audit conditional shortage decisions."""

import argparse
import json
from pathlib import Path

from . import shared_coverage_results as prior
from .logical_scan_results import summarize
from .verified_pair_results import validate

SEEDS = ("42", "7", "0", "11", "123")


def previous(root):
    data = prior.previous(root)
    archive = json.loads(
        (root / "normal_parts_shared_coverage_results.json").read_text()
    )
    for name, pairs in data.items():
        for seed, rows in pairs.items():
            rows.update(prior.audit(rows, archive[name][seed])["joint"]["changes"])
    return data


def decisions(rows, record, reference=None):
    if record["images"].keys() != rows.keys():
        raise ValueError("Incomplete inventory check")
    if record["minimum"] <= 0 or record["radius"] <= 0:
        raise ValueError("Invalid visible component estimate")
    if reference and (
        record["limits"] != reference["limits"] or record["index"] != reference["index"]
    ):
        raise ValueError("Original calibration changed")
    result = {
        k: {} for k in ("rotated", "mobile", "percentile", "residual", "combined")
    }
    for key, (t, z) in record["images"].items():
        if rows[key][0] != t:
            raise ValueError("Truth mismatch")
        if z is not None:
            total, rest, proposal = z
            validate(proposal, t)
            if not 0 <= rest <= total:
                raise ValueError("Invalid residual counts")
            low = total < record["limits"][3]
            outside = rest < record["minimum"]
            flags = {
                "rotated": True,
                "mobile": low,
                "percentile": total < record["limits"][4],
                "residual": outside,
                "combined": low or outside,
            }
            for rule, active in flags.items():
                if active:
                    result[rule][key] = proposal
        if reference:
            for rule in ("rotated", "mobile", "percentile"):
                if (
                    result[rule].get(key, [t, 0, 0])[1:]
                    != reference["images"][key][rule]
                ):
                    raise ValueError(f"{rule} disagreement on {key}")
    return result


def compare(rows, alarms):
    reports = {}
    for rule in ("rotated", "percentile", "combined"):
        diff = {k: v for k, v in alarms[rule].items() if k not in alarms["mobile"]}
        reports[rule] = {"changes": diff, "metrics": summarize(rows | diff)}
    return reports


def run(root, directory=None):
    data = previous(root)
    routes = json.loads((root / "normal_parts_logical_scan_results.json").read_text())
    mobile = json.loads((root / "normal_parts_mobile_scan_results.json").read_text())
    studies = (
        {s: json.loads((directory / f"{s}.json").read_text()) for s in SEEDS}
        if directory
        else json.loads(
            (root / "normal_parts_residual_inventory_results.json").read_text()
        )
    )
    report = {}
    for name, pairs in data.items():
        report[name] = {}
        for seed, rows in pairs.items():
            base = summarize(rows)
            out = {"prior": base, "combined": {"metrics": base, "changes": {}}}
            if routes[name][seed]["route"] == "mobile":
                alarms = decisions(rows, studies[seed], mobile[name][seed])
                out.update(compare(rows, alarms))
            report[name][seed] = out
    (mobile_product,) = {
        name
        for name, pairs in routes.items()
        if any(r["route"] == "mobile" for r in pairs.values())
    }
    extra = {}
    for s in SEEDS:
        study = studies[s]
        if study is None:
            extra[s] = None
            continue
        alarm = decisions(data[mobile_product]["42"], study)
        extra[s] = {
            rule: {
                "count": len(cases),
                "added": {k: v for k, v in cases.items() if k not in alarm["mobile"]},
            }
            for rule, cases in alarm.items()
        }
    return studies if directory else {"products": report, "mobile_only": extra}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path("."), args.directory), allow_nan=False, separators=(",", ":")
        )
    )
