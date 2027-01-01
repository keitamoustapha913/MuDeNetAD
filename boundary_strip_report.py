"""Recount optional profile edits on the frozen five-collection masks."""

import json
from pathlib import Path

from normal_parts.live_evaluate import report

NAMES = [
    f"{name}_{limit}_{mode}"
    for name in ("paint", "mixed", "agree")
    for limit in (0.95, 0.99)
    for mode in ("add", "both")
]


def prior():
    tables = {}
    for line in Path("paired_fresh_42.txt").read_text().splitlines():
        p, k, n, _, _, h, a = line.split()
        table = tables.setdefault(p, {})
        if k in table:
            raise ValueError("Duplicate photo")
        table[k] = list(map(int, (n, h, a)))
    return tables


def read(seed, original):
    archive = list(
        map(json.loads, Path(f"boundary_strip_{seed}.txt").read_text().splitlines())
    )
    if [p for p, _ in archive] != list(original):
        raise ValueError("Wrong collections")
    for p, rows in archive:
        for k, variants in rows.items():
            n, h, a = original[p][k]
            if not a or len(variants) != len(NAMES):
                raise ValueError("Missing or unexpected edits")
            for name, (m, g, b) in zip(NAMES, variants, strict=True):
                if m != n or b <= 0 or not 0 <= g <= min(n, b):
                    raise ValueError("Invalid counts")
                if name.endswith("_add") and not 0 <= g - h <= b - a:
                    raise ValueError("Addition removed pixels")
    return dict(archive)


def tables(original, archive, index):
    out = {p: t.copy() for p, t in original.items()}
    for p, rows in archive.items():
        out[p].update({k: variants[index] for k, variants in rows.items()})
    return out


def changes(original, new, weak=False):
    diffs = []
    for p, t in original.items():
        for k, (n, h, a) in t.items():
            if k.startswith("structural_anomalies/") and (
                not weak or (a > 0 and 4 * h < n + a)
            ):
                _, g, b = new[p][k]
                diffs.append(200 * g / (n + b) - 200 * h / (n + a))
    return (
        len(diffs),
        sum(x > 0 for x in diffs),
        sum(x < 0 for x in diffs),
        round(sum(diffs) / len(diffs), 5),
    )


def show(seed, name, original, t):
    stats = report(t)
    a = stats["all"]
    s = a["structural_anomalies"]
    print(
        seed,
        name,
        *[
            round(x, 5)
            for x in (
                a["logical_anomalies"]["pooled"],
                s["pooled"],
                s["mean"],
                a["combined"]["pooled"],
            )
        ],
        stats["passed"],
        changes(original, t),
        changes(original, t, True),
    )


def guarded(original, archive):
    from boundary_strip import bounded

    candidate = tables(original, archive, NAMES.index("paint_0.95_add"))
    return {
        p: {
            k: candidate[p][k] if bounded(v[2], candidate[p][k][2]) else v
            for k, v in t.items()
        }
        for p, t in original.items()
    }


def gate_report():
    original = prior()
    for seed in (42, 7, 13, 29):
        archive = read(seed, original)
        t = guarded(original, archive)
        show(seed, "guarded", original, t)
        s = report(t)
        for p, r in s["products"].items():
            print(
                p,
                *(
                    round(r[g]["pooled"], 4)
                    for g in ("logical_anomalies", "structural_anomalies", "combined")
                ),
                round(r["structural_anomalies"]["mean"], 4),
            )


if __name__ == "__main__":
    original = prior()
    show(42, "original", original, original)
    for seed in (42, 7):
        archive = read(seed, original)
        for i, name in enumerate(NAMES):
            show(seed, name, original, tables(original, archive, i))
    gate_report()
