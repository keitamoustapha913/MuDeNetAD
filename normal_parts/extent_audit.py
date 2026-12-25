"""Measure the contribution of partial coverage to structural localization error."""

import json
from pathlib import Path

from .component_shadow_results import audit, previous


def baseline(root):
    data = previous(root)
    studies = json.loads(
        (root / "normal_parts_component_shadow_results.json").read_text()
    )
    for name, pairs in studies.items():
        for seed, study in pairs.items():
            rows = data[name][seed]
            checks = audit(rows, study)
            if checks != study["controls"]:
                raise ValueError("Shadow control mismatch")
            rows.update(checks["hard_types_padded"]["changes"])
    return data


def contribution(rows):
    totals = {
        k: {"images": 0, "fp": 0, "fn": 0, "loss": 0.0}
        for k in ("empty", "disjoint", "smaller", "equal", "larger")
    }
    for key, (t, h, p) in rows.items():
        if not key.startswith("structural_anomalies/"):
            continue
        if not 0 <= h <= min(t, p) or t <= 0:
            raise ValueError("Invalid structural counts")
        if not p:
            k = "empty"
        elif not h:
            k = "disjoint"
        elif p < t:
            k = "smaller"
        else:
            k = "equal" if p == t else "larger"
        part = totals[k]
        part["images"] += 1
        part["fp"] += p - h
        part["fn"] += t - h
        part["loss"] += 1 - 2 * h / (t + p)
    return totals


if __name__ == "__main__":
    print(
        json.dumps(
            {
                name: {seed: contribution(rows) for seed, rows in pairs.items()}
                for name, pairs in baseline(Path(".")).items()
            },
            indent=2,
        )
    )
