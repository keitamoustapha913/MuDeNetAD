"""Recount alternatives with the same global, fixed-region and mobile masks."""

import json
from pathlib import Path

import numpy as np

from moving_pair_report import archive, review
from normal_parts.live_evaluate import report
from normal_parts.shared_lift_report import read
from normal_parts.shared_pairs_report import fallback
from normal_parts.shared_totals_report import summary


def data(seed):
    groups, old, _ = read(seed)
    fixed = fallback(groups, old, "pair_log")
    original = {
        p: {k: [n, *opts.get("review", [0, 0])] for k, (n, opts) in rows.items()}
        for p, rows in fixed.items()
    }
    mobile = {}
    for i in range(5):
        p, n, payload = json.loads(Path(f"moving_roles_{i}.txt").read_text())
        if p in mobile or n <= 0:
            raise ValueError("Invalid collection")
        mobile[p] = payload
        if payload is None:
            continue
        count, size, models, rows = payload
        if rows.keys() != original[p].keys():
            raise ValueError("Missing cases")
        for expected, matches, enabled, limit in models.values():
            if (
                sum(expected) != count
                or not 0 <= matches <= size
                or not 0 <= limit < np.inf
            ):
                raise ValueError("Bad inventory")
        for k, (area, priors, proposals) in rows.items():
            if area != original[p][k][0]:
                raise ValueError("Different annotation")
            for name, (value, h, a) in proposals.items():
                if (
                    not models[name][2]
                    or not 0 <= value < np.inf
                    or not 0 <= h <= min(area, a)
                ):
                    raise ValueError("Bad proposal")
            for h, a in priors.values():
                if not 0 <= h <= min(area, a):
                    raise ValueError("Bad initial mask")
    if mobile.keys() != original.keys():
        raise ValueError("Incomplete coverage")
    return original, mobile


def merge(initial, mobile, seed, method, priority="mobile", role_seed=None):
    out = {p: t.copy() for p, t in initial.items()}
    for p, payload in mobile.items():
        if payload is None:
            continue
        _, _, models, rows = payload
        key = f"{role_seed or seed}_{int(method == 'shuffle')}"
        for k, (area, priors, proposals) in rows.items():
            if priority == "fixed" and initial[p][k][2]:
                continue
            counts = priors.get(str(seed))
            if not counts and method != "base" and key in proposals:
                value, h, a = proposals[key]
                if method == "raw" or value > models[key][3]:
                    counts = [h, a]
            if counts or priority == "exclusive":
                out[p][k] = [area, *(counts or [0, 0])]
    return out


def controls(mobile, seed):
    # Earlier archives cover screw bags only. They are used for comparison.
    p = "screw_bag"
    records = mobile[p][-1]
    prior = json.loads(Path("moving_inspector_results.txt").read_text())[str(seed)]
    if {k: [n, *a.get(str(seed), [0, 0])] for k, (n, a, _) in records.items()} != prior:
        raise ValueError("Earlier mobile predictions changed")
    _, pair = review(archive()[1], f"pair{seed}")
    return {
        k: d if d[2] else pair["test/" + k].get("calibrated", d)
        for k, d in prior.items()
    }


if __name__ == "__main__":
    for seed in (42, 7):
        original, mobile = data(seed)
        print(seed, "fixed", summary(report(original)["all"]))
        print("explicit", summary(report({"bag": controls(mobile, seed)})["all"]))
        for priority in ("fixed", "mobile", "exclusive"):
            for method in ("base", "shuffle", "raw", "calibrated"):
                stats = report(merge(original, mobile, seed, method, priority))
                print(
                    seed,
                    priority,
                    method,
                    summary(stats["all"]),
                    summary(stats["products"]["screw_bag"]),
                )
        if seed == 42:
            for role_seed in (13, 29):
                for method in ("shuffle", "calibrated"):
                    rows = merge(original, mobile, seed, method, "exclusive", role_seed)
                    print(
                        role_seed,
                        method,
                        summary(report(rows)["products"]["screw_bag"]),
                    )
