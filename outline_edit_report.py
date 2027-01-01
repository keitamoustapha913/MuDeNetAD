"""Audit neural alternatives and distinguish correspondence from mask quality."""

import json
from pathlib import Path

from curved_consensus_audit import records
from normal_parts.live_evaluate import report


def proposals(original, row):
    n, h, p = original
    k, a, j, b, matched = row
    if not (
        matched in (0, 1)
        and 0 < b <= min(a, p)
        and 0 <= j <= min(h, k, b)
        and 0 <= h - j <= p - b
        and 0 <= k - j <= a - b
        and h + k - j <= n
    ):
        raise ValueError("Impossible overlap")
    candidate = [n, k, a]
    edits = {"all": candidate}
    if 4 * b >= 3 * min(a, p):
        edits["fixed"] = candidate
    if matched:
        edits.update(match=candidate, trim=[n, j, b], grow=[n, h + k - j, p + a - b])
    return edits


def load(seed, base):
    result = {}
    for i in range(5):
        name, s, count, rows = json.loads(
            Path(f"outline_edit_{seed}_{i}.txt").read_text()
        )
        if (
            s != seed
            or name in result
            or count != len(base[name])
            or not rows.keys() <= base[name].keys()
        ):
            raise ValueError("Unexpected archive")
        result[name] = {k: proposals(base[name][k], row) for k, row in rows.items()}
    return result


def compare(base, data, mode):
    result = {}
    stats = {}
    for name, table in base.items():
        updated = table.copy()
        counts = {
            kind: [0, 0, 0] for kind in ("logical_anomalies", "structural_anomalies")
        }
        for k, variants in data[name].items():
            if mode not in variants:
                continue
            n, h, p = table[k]
            _, j, b = variants[mode]
            diff = j * (n + p) - h * (n + b)
            counts[k.split("/")[0]][0 if diff > 0 else 1 if diff < 0 else 2] += 1
            updated[k] = variants[mode]
        result[name] = updated
        stats[name] = counts
    return report(result), stats


def show(metrics):
    return [
        round(metrics[k]["pooled"], 4)
        for k in ("logical_anomalies", "structural_anomalies", "combined")
    ] + [round(metrics["structural_anomalies"]["mean"], 4)]


if __name__ == "__main__":
    base = records(42)
    print("original", show(report(base)["all"]))
    for seed in (42, 7):
        data = load(seed, base)
        for mode in ("all", "fixed", "match", "trim", "grow"):
            summary, stats = compare(base, data, mode)
            counts = [
                [sum(s[kind][i] for s in stats.values()) for i in range(3)]
                for kind in next(iter(stats.values()))
            ]
            print(seed, mode, show(summary["all"]), summary["passed"], counts)
            if mode == "match":
                for name, group in summary["products"].items():
                    print(name, show(group), *stats[name].values())
