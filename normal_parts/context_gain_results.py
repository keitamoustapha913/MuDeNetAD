"""Replay paired quality decisions and bound intersection using saved counts."""

import json
import lzma
import sys
from pathlib import Path

from .context_gain import accept
from .ring_trust_results import audit, describe, pooled, prior, read


def overlap(a, b, truth):
    # This proves agreement for replay only. Inference compares masks directly.
    if a[0] + b[0] > truth:
        return True
    raise ValueError("Counts cannot prove overlap. Compare actual masks.")


def replay(rows, control, first, second, mode):
    rule = mode if mode in ("supported", "quality_only") else "size"
    new = {name: r.copy() for name, r in rows.items()}
    for n, r in rows.items():
        for data in (first, second):
            audit(data[n], r)
        for k, (truth, _, area) in r.items():
            local = control[n]["images"][k][1]
            if mode != "no_control" and any(v.startswith("16") for v in local):
                continue
            selected = []
            for data in (first, second):
                _, opts, _, q = data[n]["images"][k]
                if opts and accept(
                    area, opts["24min"][1], q, data[n]["limits"][1], rule
                ):
                    selected.append(opts["24min"])
                else:
                    selected.append(None)
            if mode in ("first", "second"):
                replacement = selected[int(mode == "second")]
            elif all(selected) and (mode == "no_control" or overlap(*selected, truth)):
                replacement = selected[0]
            else:
                replacement = None
            if replacement:
                new[n][k] = [truth, *replacement]
    return new


def report(rows, control, a, b):
    for mode in (
        "first",
        "second",
        "no_control",
        "paired",
        "supported",
        "quality_only",
    ):
        result = replay(rows, control, a, b, mode)
        changes = [
            (n, k, v)
            for n, r in result.items()
            for k, v in r.items()
            if v != rows[n][k]
        ]
        passed = sum(
            x > cut
            for r in result.values()
            for x, cut in zip(describe(r)[:3], (80, 85, 80), strict=True)
        )
        print(mode, len(changes), passed, describe(pooled(result)), changes[:4])


def compact(prefix, rows):
    data = {n: json.loads(Path(prefix + n + ".json").read_text()) for n in rows}
    for record in data.values():
        for row in record["images"].values():
            if not row[1]:
                row[2:] = [0.0, 0.0]
    return data


if __name__ == "__main__":
    rows = prior(1042)
    control = read(Path("normal_parts_ring_exchange.json.xz"))
    first = read(Path("normal_parts_ring_trust.json.xz"))
    path = Path("normal_parts_context_gain.json.xz")
    other = (
        [compact(prefix, rows) for prefix in sys.argv[1:]]
        if len(sys.argv) > 1
        else read(path)
    )
    for base in (rows, prior(42)):
        report(base, control, first, other[0])
        if len(other) == 3:
            report(base, control, *other[1:])
    if len(sys.argv) == 4:
        with lzma.open(path, "wt") as f:
            json.dump(other, f, allow_nan=False)
