"""Recount new shortage masks separately from previously accepted alarms."""

import argparse
import json
from pathlib import Path

from . import residual_inventory_results as prior
from .inventory_vote import accepts
from .logical_scan_results import summarize
from .verified_pair_results import validate

ADDITIONAL = ("19", "29", "37")
RULES = ("first", "any", "unanimous", "rotated", "majority")


def score(alarms):
    """Distinguish a logical detection from a free-space mask on a damaged part."""
    logical = [
        200 * h / (t + p)
        for k, (t, h, p) in alarms.items()
        if k.startswith("logical_anomalies/")
    ]
    return {
        "logical": len(logical),
        "mean_logical_dice_on_alarms": sum(logical) / len(logical) if logical else None,
        "structural": sum(k.startswith("structural_anomalies/") for k in alarms),
        "clean": sum(k.startswith("good/") for k in alarms),
    }


def audit(rows, reference, study):
    original = prior.decisions(rows, reference)["combined"]
    if study["images"].keys() != rows.keys():
        raise ValueError("Incomplete inventory vote")
    if (
        len(study["fit"]) != 3
        or len(study["areas"]) != 3
        or min(*study["areas"], study["region"]) <= 0
    ):
        raise ValueError("Expected three movement regions")
    changes = {k: {} for k in RULES}
    unsupported = []
    for key, item in study["images"].items():
        rotated = reference["images"][key][1] is not None
        if item is None:
            if rotated:
                raise ValueError("Missing rotated candidate")
            continue
        raw, counts, proposal = item
        if not (raw or rotated) or len(counts) != 3:
            raise ValueError("Invalid candidate")
        validate(proposal, rows[key][0])
        votes = []
        for (total, rest), (index, radius, minimum, outside) in zip(
            counts, study["fit"], strict=True
        ):
            if not (
                0 <= rest <= total
                and 0 <= index <= 5
                and radius > 0
                and 0 < outside <= minimum
            ):
                raise ValueError("Invalid calibration or counts")
            votes.append(total < minimum or rest < outside)
        if key in original:
            if not any(votes):
                unsupported.append(key)
            continue
        flags = {
            "first": votes[0],
            "any": any(votes),
            "unanimous": all(votes),
            "rotated": rotated and sum(votes) >= 2,
            "majority": accepts(raw, rotated, False, votes),
        }
        for rule, flag in flags.items():
            if flag and proposal[2]:
                changes[rule][key] = proposal
    return {
        "original": len(original),
        "unsupported_prior": unsupported,
        "added": changes,
        "summary": {
            "prior": score(original),
            **{method: score(original | new) for method, new in changes.items()},
        },
    }


def run(root, directory=None, *, return_rows=False):
    rows = prior.previous(root)
    routes = json.loads((root / "normal_parts_logical_scan_results.json").read_text())
    (name,) = {
        n
        for n, pairs in routes.items()
        if any(v["route"] == "mobile" for v in pairs.values())
    }
    base = json.loads(
        (root / "normal_parts_residual_inventory_results.json").read_text()
    )
    if directory:
        archive = {
            key: json.loads((directory / f"{key}.json").read_text())
            for key in (*prior.SEEDS, *ADDITIONAL, *("prior_" + s for s in ADDITIONAL))
        }
    else:
        archive = json.loads(
            (root / "normal_parts_inventory_vote_results.json").read_text()
        )
    studies = {}
    for seed in (*prior.SEEDS, *ADDITIONAL):
        reference = base[seed] if seed in base else archive["prior_" + seed]
        study = archive[seed]
        if study is None:
            studies[seed] = None
            continue
        studies[seed] = audit(rows[name]["42"], reference, study)
    report = {}
    for product, pairs in rows.items():
        report[product] = {}
        for seed, images in pairs.items():
            if routes[product][seed]["route"] == "mobile":
                alarms = prior.decisions(images, base[seed])
                images.update(prior.compare(images, alarms)["combined"]["changes"])
                if studies[seed]:
                    images.update(studies[seed]["added"]["majority"])
            report[product][seed] = summarize(images)
    if return_rows:
        return rows
    return archive if directory else {"products": report, "mobile_only": studies}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    args = parser.parse_args()
    print(
        json.dumps(
            run(Path("."), args.directory), allow_nan=False, separators=(",", ":")
        )
    )
