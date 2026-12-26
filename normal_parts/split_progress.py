"""Audit the bounded material rule and replay the shared five-product comparison."""

from pathlib import Path

import numpy as np

from .abundance_progress import verified_rows
from .agreement_progress import group
from .branch_results import recount
from .independent_results import brief
from .repair_audit import change
from .split_comparison import GROUPS, STARTS
from .split_inspector import capacity
from .substance_results import read, summarize


def bounded(prior, updates, limit):
    result = prior.copy()
    for k, (t, h, p) in updates.items():
        a, b, c = prior[k]
        if t != a or not 0 <= b <= h <= t or not 0 <= h - b <= p - c or p <= c:
            raise ValueError("Invalid expansion")
        if p <= limit:
            result[k] = [t, h, p]
    return result


def material(root):
    base = read(root / "normal_parts_density_live.json.xz")
    changes = read(root / "normal_parts_split_comparison.json.xz")
    radii = {}
    live = {}
    for s, j in (("42", 0), ("7", -1)):
        rec = read(root / f"normal_parts_split_live_{s}.json.xz")
        if rec["route"] != "material" or rec["starts"] != [
            STARTS[i] for i in GROUPS[j]
        ]:
            raise ValueError("Unexpected route or starts")
        radii.update(zip(rec["starts"], rec["radii"], strict=True))
        live[s] = rec["images"]
    for s, record in base.items():
        prior = record["images"]
        reports = []
        for j, (indices, updates) in enumerate(zip(GROUPS, changes[s], strict=True)):
            limit = min(capacity(radii[STARTS[i]]) for i in indices)
            rows = bounded(prior, updates, limit)
            reports.append(brief(summarize(rows)))
            if j == (0 if s == "42" else len(GROUPS) - 1):
                if rows != live[s]:
                    raise ValueError("Integrated counts differ")
                print(
                    s,
                    "before/after",
                    brief(summarize(prior)),
                    reports[-1],
                    change(prior, rows),
                )
        print(s, "ranges", np.min(reports, axis=0), np.max(reports, axis=0))
    return live


def progress(root, completions=None, *, trimmed=False, verified=None):
    boxes = material(root)
    ref = read(root / "normal_parts_twelve_votes.json.xz")
    branches = read(root / "normal_parts_branch_votes.json.xz")
    original = verified_rows(root)[0]["42"]
    groups = np.arange(12).reshape(2, 6)
    for i, offset in enumerate((0, 1000)):
        mobile = group(root, offset)[0]
        for k, item in branches.items():
            mobile[k] = recount(ref[k], item, groups, None)[i].tolist()
        if completions is not None:
            from math import comb

            index = i * (comb(12, 6) - 1)
            for k, changes in completions.items():
                for indices, counts in changes:
                    if index in indices:
                        if trimmed:
                            t, h, p = counts
                            a, b, c = mobile[k]
                            if (
                                verified is not None
                                and k in verified
                                and counts == verified[k][i]
                            ):
                                if t != a or not 0 <= h <= min(p, t):
                                    raise ValueError("Invalid replacement")
                                mobile[k] = counts
                                continue
                            if (
                                t != a
                                or not 0 <= h <= min(p, t)
                                or abs(h - b) > abs(p - c)
                                or (p - c) * (h - b) < 0
                            ):
                                raise ValueError("Invalid change in warning size")
                            mobile[k] = counts
                        else:
                            mobile = bounded(mobile, {k: counts}, float("inf"))
        rows = original | {"breakfast_box": boxes["42"], "screw_bag": mobile}
        merged = {
            k.replace("/", f"/{p}/", 1): v
            for p, items in rows.items()
            for k, v in items.items()
        }
        reports = {k: summarize(v) for k, v in rows.items()}
        print(offset, "photos", len(merged), "pooled", brief(summarize(merged)))
        print(
            "passed",
            sum(
                r[m]["passed"]
                for r in reports.values()
                for m in ("logical_anomalies", "structural_anomalies", "combined")
            ),
        )
        for k, r in reports.items():
            print(k, brief(r))


if __name__ == "__main__":
    progress(Path("."))
