"""Audit complementary fallback proposals on all empty predictions."""

import json
from pathlib import Path

from context_weave_transfer_report import load, source
from normal_parts.live_evaluate import report


def decide(local, votes, method):
    n, h, p = local
    selected = set()
    for name, (edge, intersection) in votes.items():
        m, g, q = edge
        actual, hits, area = intersection
        if (
            n != m
            or n != actual
            or not (
                0 <= hits <= min(h, g)
                and 0 <= area - hits <= min(p - h, q - g)
                and h + g - hits <= n
            )
        ):
            raise ValueError("Invalid intersection")
        if area or method == "photo":
            selected.add(name)
    if method == "distance":
        return bool(selected & {"distance0", "distance1"})
    if method == "both":
        return {"net0", "net1"} <= selected
    return bool(selected & {"net0", "net1"})


def data():
    original = source()
    local = dict(
        map(json.loads, Path("local_outline_results.txt").read_text().splitlines())
    )
    votes = {}
    for i in range(5):
        p, total, rows = load(f"context_rescue_{i}.txt")
        name, (_, old) = load(f"context_streak_{i}.txt")
        table = local[p]["rows"]
        if (
            name != p
            or total != len(original[p])
            or {k: d[0] for k, d in table.items()}
            != {k: d[0] for k, d in original[p].items()}
        ):
            raise ValueError("Different source")
        for kind, ref in old.items():
            if {k: v[0][kind][0] for k, v in rows.items() if kind in v[0]} != {
                k: d for k, d in ref.items() if table[k][2]
            }:
                raise ValueError("Primary run changed")
        votes[p] = rows
    if votes.keys() != original.keys():
        raise ValueError("Incomplete coverage")
    return original, local, votes


def combined_tables():
    from context_weave_edge_report import data as edge_data
    from context_weave_edge_report import update

    original, local, votes = data()
    before, edges = edge_data()
    if original != before:
        raise ValueError("Different initial masks")
    tables = {}
    for p, t in original.items():
        new = update(t, edges[p], 3, 2)
        for k, d in local[p]["rows"].items():
            if bool(new[k][2]) != bool(t[k][2]):
                raise ValueError("Edge review changed eligibility")
            if (
                not t[k][2]
                and d[2]
                and decide(d, votes[p].get(k, [{}, {}])[0], "overlap")
            ):
                new[k] = d
        tables[p] = new
    return tables


def combined():
    return report(combined_tables())


def results():
    original, local, votes = data()
    for method in ("none", "local", "photo", "distance", "overlap", "both"):
        for i in (0, 1):
            updated = {p: t.copy() for p, t in original.items()}
            changes = []
            for p, table in updated.items():
                for k, d in local[p]["rows"].items():
                    if table[k][2] or not d[2] or method == "none":
                        continue
                    if method == "local" or decide(
                        d, votes[p].get(k, [{}, {}])[i], method
                    ):
                        table[k] = d
                        changes.append((p, k, d))
            summary = report(updated)
            s = summary["all"]["structural_anomalies"]
            yield (
                method,
                i,
                s["overlap"],
                s["healthy_alarms"],
                s["pooled"],
                s["mean"],
                summary["all"]["combined"]["pooled"],
                summary["passed"],
                changes,
            )


if __name__ == "__main__":
    for *stats, changes in results():
        print(*stats, len(changes), changes[:3])
    totals = combined()
    for p, groups in (totals["products"] | {"all": totals["all"]}).items():
        print(p, [(k, g["pooled"], g["mean"], g["overlap"]) for k, g in groups.items()])
