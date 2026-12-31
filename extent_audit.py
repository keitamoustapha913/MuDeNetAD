"""Replay alternative mask selection rules on measured per-image counts."""

import json
import sys
from pathlib import Path

from extent_review import closer, supported
from normal_parts.live_evaluate import score
from patch_context_audit import accept


def changes(base, fine, estimates):
    if set(estimates) != {"42", "7"}:
        raise ValueError("Both extent fits are required")
    direct = estimates["42"]["rows"]
    if direct.keys() != estimates["7"]["rows"].keys():
        raise ValueError("Mismatched extent candidates")
    outputs = {
        k: {}
        for k in (
            "larger",
            "guarded",
            "unrestricted",
            "direct",
            "direct7",
            "guarded42",
            "guarded7",
            "supported42",
            "supported7",
        )
    }
    for k, row in direct.items():
        area = base[k][2]
        proposal = fine[k][2]
        same = True
        bounded = True
        for fit in estimates.values():
            n, h, p = fit["rows"][k]
            if n != base[k][0] or not 0 <= h <= min(n, p):
                raise ValueError("Invalid extent counts")
            same &= closer(area, proposal, p)
            bounded &= supported(area, proposal, p)
        if same:
            outputs["unrestricted"][k] = fine[k]
        if 0 < area < proposal:
            outputs["larger"][k] = fine[k]
            outputs["direct"][k] = row
            outputs["direct7"][k] = estimates["7"]["rows"][k]
            if bounded:
                outputs["supported42"][k] = row
                outputs["supported7"][k] = estimates["7"]["rows"][k]
            if same:
                outputs["guarded"][k] = fine[k]
                outputs["guarded42"][k] = row
                outputs["guarded7"][k] = estimates["7"]["rows"][k]
    return outputs


def audit(reference, outlines, context, results):
    base = {}
    for line in reference.read_text().splitlines()[1:]:
        name, k, *counts = line.split()
        base.setdefault(name, {})[k] = list(map(int, counts))

    def runs(path):
        rows = list(map(json.loads, path.read_text().splitlines()))
        if len(rows) != len(base) or set(dict(rows)) != set(base):
            raise ValueError("Incomplete or duplicate product list")
        return dict(rows)

    fine = runs(outlines)
    verified = runs(context)
    extent = runs(results)
    out = {}
    for product, rows in base.items():
        scores = verified[product]["scores"]
        expected = accept(scores["42_1"], 0.95) & accept(scores["7_1"], 0.95)
        proposals = fine[product]["rows"]
        if set(extent[product]["42"]["rows"]) != expected or set(proposals) != set(
            rows
        ):
            raise ValueError("Incomplete image coverage")
        if any(
            v[0] != rows[k][0] or verified[product]["areas"][k] != v[2]
            for k, v in proposals.items()
        ):
            raise ValueError("Changed reference or candidate area")
        for mode, updates in changes(rows, proposals, extent[product]).items():
            updated = rows | updates
            out.setdefault(mode, {})[product] = {
                "changes": updates,
                "metrics": {
                    g: score(updated, g)
                    for g in ("logical_anomalies", "structural_anomalies", "combined")
                },
            }
    return out


if __name__ == "__main__":
    print(json.dumps(audit(*map(Path, sys.argv[1:])), allow_nan=False))
