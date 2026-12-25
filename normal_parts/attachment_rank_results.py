"""Audit local direction, endpoint recognition and repair priority controls."""

import argparse
import json
import lzma
from pathlib import Path

from .embedding_extent_results import baseline, combine
from .logical_scan_results import summarize
from .verified_pair_results import validate

MODES = (
    "raw",
    "confident",
    "short",
    "half",
    "tip",
    "both",
    "verified",
    "contrast",
    "pair",
    "unrestricted",
)


def previous(root):
    data = baseline(root)
    records = json.loads(
        (root / "normal_parts_embedding_extent_results.json").read_text()
    )
    for name, pairs in data.items():
        for seed, rows in pairs.items():
            study = records[name][seed]
            if study is not None:
                rows = combine(rows, study["controls"])
                if summarize(rows) != study["selected"]["report"]:
                    raise ValueError("Invalid neighborhood replay")
                pairs[seed] = rows
    return data


def decisions(rows, base):
    if rows.keys() != base.keys():
        raise ValueError("Different image set")
    predictions = {m: {} for m in MODES}
    for key, (_, _, _, _, masks) in rows.items():
        for name, counts in masks.items():
            validate(counts, base[key][0])
            if not counts[2]:
                raise ValueError("Empty proposal")
            predictions[name][key] = counts
    controls = {}
    for mode, candidates in predictions.items():
        changes = {k: v for k, v in candidates.items() if not base[k][2]}
        controls[mode] = {
            "changes": changes,
            "fallback": summarize(base | changes),
            "first": summarize(base | candidates),
        }
    return controls


def audit(record, full, base):
    rows = record["images"]
    controls = decisions(rows, base)
    if full["images"].keys() != base.keys():
        raise ValueError("Missing complete detector images")
    evidence = {}
    replace = {"separate": {}, "supported": {}}
    for key, (prior, candidate, info) in full["images"].items():
        if prior != base[key] or candidate != rows[key][-1].get(
            "contrast", [prior[0], 0, 0]
        ):
            raise ValueError(f"Different branch measurements for {key}")
        if (info is not None) != bool(candidate[2]):
            raise ValueError("Missing conflict data")
        if info is None:
            continue
        overlap = info["overlap"]
        if not 0 <= overlap <= min(prior[2], candidate[2]):
            raise ValueError("Invalid intersection")
        allowed = not prior[2] or (
            min(rows[key][3]) >= 16 and info["weakest"] > full["limit"]
        )
        if info["separate"] != (not overlap) or info["supported"] != (
            not overlap and allowed
        ):
            raise ValueError("Decision disagrees with evidence")
        for rule, changes in replace.items():
            if info[rule]:
                changes[key] = candidate
        evidence[key] = info
    return {
        **{k: v for k, v in record.items() if k != "images"},
        "positive": {k: v for k, v in rows.items() if v[-1]},
        "limit": full["limit"],
        "evidence": evidence,
        "controls": controls,
        "priority": {
            k: {"changes": v, "report": summarize(base | v)} for k, v in replace.items()
        },
    }


def collect(directory, root):
    routes = json.loads((root / "normal_parts_consensus_results.json").read_text())
    output = {}
    for name, pairs in previous(root).items():
        for seed, rows in pairs.items():
            if not routes[name][seed]["active"]:
                continue

            def load(kind, name=name, seed=seed):
                with lzma.open(directory / f"{kind}_{name}_{seed}.xz") as f:
                    return json.load(f)

            output.setdefault(name, {})[seed] = audit(load("rank"), load("full"), rows)
    return output


def replay_rows(root):
    data = json.loads((root / "normal_parts_attachment_rank_results.json").read_text())
    routes = json.loads((root / "normal_parts_consensus_results.json").read_text())
    reports = {}
    for product, pairs in previous(root).items():
        reports[product] = {}
        for seed, rows in pairs.items():
            study = data.get(product, {}).get(seed)
            if routes[product][seed]["active"] != (study is not None):
                raise ValueError("Missing or unexpected attachment study")
            if study is not None:
                raw = {k: study["positive"].get(k, [[], [], [], [], {}]) for k in rows}
                full = {
                    "images": {
                        k: [
                            prior,
                            raw[k][-1].get("contrast", [prior[0], 0, 0]),
                            study["evidence"].get(k),
                        ]
                        for k, prior in rows.items()
                    },
                    "limit": study["limit"],
                }
                rebuilt = audit({"images": raw}, full, rows)
                for key in ("controls", "priority"):
                    if rebuilt[key] != study[key]:
                        raise ValueError("Archived metric mismatch")
                rows = rows | rebuilt["priority"]["supported"]["changes"]
            reports[product][seed] = rows
    return reports


def summary(root):
    return {
        name: {
            seed: {"images": len(rows), "metrics": summarize(rows)}
            for seed, rows in pairs.items()
        }
        for name, pairs in replay_rows(root).items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    args = parser.parse_args()
    root = Path(".")
    output = summary(root) if args.directory is None else collect(args.directory, root)
    print(json.dumps(output, separators=(",", ":"), allow_nan=False))
