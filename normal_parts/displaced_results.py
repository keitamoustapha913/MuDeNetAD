"""Check displacement predictions against two independent incoming inspectors."""

import json
from pathlib import Path

from .fragment_search_results import compare
from .substance_results import baseline, combine, read, summarize
from .turn_progress import extend


def incoming(root):
    records = read(root / "normal_parts_turn_support.json.xz")
    return {s: extend(old, records[s]) for s, old in baseline(root).items()}


def replay(old, record, seed):
    data = record["images"][seed]
    if data.keys() - old.keys():
        raise ValueError("Unrecognized photograph")
    stage = {"limits": record["limits"], "images": {}}
    for key, row in old.items():
        choices = data.get(key, {})
        stage["images"][key] = [row[0], {n: v[0][1:] for n, v in choices.items()}]
        for proposal, shared in choices.values():
            combine(row, proposal, shared)
    silent = compare(old, stage)
    results = {}
    for mode, rows in silent.items():
        if mode in ("selected", "before"):
            continue
        overlap = rows.copy()
        replace = rows.copy()
        disjoint = rows.copy()
        for key, options in data.items():
            if mode not in options:
                continue
            proposal, shared = options[mode]
            replace[key] = proposal
            if shared[2]:
                overlap[key] = combine(old[key], proposal, shared)
            else:
                disjoint[key] = proposal
        results[mode] = {
            "silent": rows,
            "expand": overlap,
            "replace": replace,
            "disjoint": disjoint,
        }
    return results


def verify(data):
    if set(data["images"]) != {"42", "7"}:
        raise ValueError("Missing prior")
    a, b = data["images"].values()

    def proposals(d):
        return {k: {n: v[0] for n, v in r.items()} for k, r in d.items()}

    if proposals(a) != proposals(b):
        raise ValueError("Proposals changed across priors")


def progress(root):
    records = read(root / "normal_parts_displaced.json.xz")
    if set(records) != {"42", "7", "13", "31"}:
        raise ValueError("Missing start")
    for record in records.values():
        verify(record)
    reports = {}
    for seed, old in incoming(root).items():
        reports[seed] = {}
        for s, record in records.items():
            runs = replay(old, record, seed)
            reports[seed][s] = {
                mode: {policy: summarize(rows) for policy, rows in policies.items()}
                for mode, policies in runs.items()
            }
    return reports


if __name__ == "__main__":
    print(json.dumps(progress(Path(".")), allow_nan=False))
