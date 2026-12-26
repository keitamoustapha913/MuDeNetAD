"""Audit geodesic refinements, local appearance votes and learned decisions."""

import json
from pathlib import Path

from .strip_progress import comparison
from .substance_results import combine, read, summarize
from .verified_pair_results import validate


def corrected(old, grown, trimmed):
    validate(grown, old[0])
    validate(trimmed, old[0])
    for a, b in ((grown, old), (old, trimmed)):
        if not 0 <= a[1] - b[1] <= a[2] - b[2]:
            raise ValueError("Invalid nested mask counts")
    result = [a + b - c for a, b, c in zip(grown, trimmed, old, strict=True)]
    validate(result, old[0])
    return result


def variants(old, data, labels, *, raw=False):
    if data.keys() != {k for k, v in old.items() if v[2]}:
        raise ValueError("Missing or unexpected warnings")
    result = {}
    for name in labels:
        modes = {kind: old.copy() for kind in ("grow", "trim", "full")}
        for key, row in data.items():
            if row.keys() - set(labels):
                raise ValueError("Unknown decision")
            if name not in row:
                if raw:
                    raise ValueError("Missing boundary")
                continue
            grown, trimmed = row[name]
            if raw:
                grown = combine(old[key], grown, trimmed)
            modes["full"][key] = corrected(old[key], grown, trimmed)
            modes["trim"][key] = trimmed
            modes["grow"][key] = grown
        result[name] = modes
    return result


def progress(root):
    data = read(root / "normal_parts_edge_trials.json.xz")
    base = comparison(root)[0]
    reports = {}
    for method, records in data.items():
        labels = [str(w) for w in (2, 4, 7, 10)]
        if method == "votes":
            labels = [f"{w}_{v}" for w in labels for v in (0.0, 0.333, 0.6)]
        elif method != "raw":
            labels = [f"{w}_{v}" for w in (2, 4, 7) for v in (0.5, 0.75, 0.9, 0.95)]
        reports[method] = {}
        for seed, old in base.items():
            results = variants(old, records[seed], labels, raw=method == "raw")
            reports[method][seed] = {
                n: {k: summarize(rows) for k, rows in modes.items()}
                for n, modes in results.items()
            }
    return reports


if __name__ == "__main__":
    print(json.dumps(progress(Path(".")), allow_nan=False))
