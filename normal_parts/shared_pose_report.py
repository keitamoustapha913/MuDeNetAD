"""Recount optional pose comparisons using the scale review as baseline."""

import base64
import gzip
import json
from pathlib import Path

from .shared_density_report import check, selected
from .shared_live_report import metrics, report


def archive(seed, aligned, base):
    path = Path(f"shared_pose_{seed}_{int(aligned)}.txt")
    p, s, mode, rows = json.loads(gzip.decompress(base64.b64decode(path.read_bytes())))
    if (s, mode) != (seed, aligned):
        raise ValueError("Wrong pose archive")
    check(base[p], rows)
    return p, rows


def apply(base, p, rows, choice):
    result = {name: b.copy() for name, b in base.items()}
    for k, (n, opts) in rows.items():
        key = choice(
            base[p][k][2], {name: (peak, a) for name, (peak, _, a) in opts.items()}
        )
        if key is not None:
            result[p][k] = [n, *opts[key][1:]]
    return result


def control(key):
    return lambda prior, opts: (
        key if not prior and opts.get(key, (0, 0))[0] > 1 else None
    )


def evaluate(seed):
    from .shared_intrusion_report import read
    from .shared_pose import choose

    base = selected(seed)
    eligible = {p for p, (enabled, _) in read(seed)[1].items() if enabled}
    for aligned in (False, True):
        p, rows = archive(seed, aligned, base)
        if eligible != {p}:
            raise ValueError("Missing or unexpected enclosure")
        for key, policy in [
            ("linear", control("1_65")),
            ("error", control("4_65")),
            ("codes", control("7_65")),
            ("review", choose),
        ]:
            result = apply(base, p, rows, policy)
            stats = report(result)
            print(seed, aligned, key, metrics(stats["products"][p]), stats["passed"])
            if aligned and key == "review":
                print(metrics(stats["all"]))
                print(
                    [
                        (k, v, base[p][k])
                        for k, v in result[p].items()
                        if base[p][k] != v
                    ]
                )


if __name__ == "__main__":
    for s in (42, 7):
        evaluate(s)
