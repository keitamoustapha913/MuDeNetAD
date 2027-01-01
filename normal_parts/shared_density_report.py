"""Recount scale warnings against the intrusion baseline."""

import base64
import gzip
import json
from pathlib import Path

from .shared_intrusion_report import combine, metrics, read, report


def archive(p, seed):
    product, s, rows = json.loads(
        gzip.decompress(
            base64.b64decode(Path(f"shared_density_{p}_{seed}.txt").read_bytes())
        )
    )
    if (product, s) != (p, seed):
        raise ValueError("Wrong archive")
    return rows


def compare(base, rows, key, margin):
    out = base.copy()
    for k, (n, opts) in rows.items():
        if base[k][2] or key not in opts:
            continue
        delta, h, a = opts[key]
        if delta > margin:
            out[k] = [n, h, a]
    return out


def selected(seed, restricted=True):
    from .shared_density import large_shift

    data = read(seed)
    result = combine(*data)
    for p, base in result.items():
        rows = archive(p, seed)
        check(base, rows)
        if restricted and not data[1][p][0]:
            continue
        for k, (n, opts) in rows.items():
            if not base[k][2] and large_shift(
                {key: (d, a) for key, (d, h, a) in opts.items()}
            ):
                base[k] = [n, *opts["local1_3"][1:]]
    return result


def check(base, rows):
    if base.keys() != rows.keys():
        raise ValueError("Incomplete coverage")
    for k, (n, opts) in rows.items():
        if base[k][0] != n or any(
            not 0 <= h <= min(n, a) or a <= 0 or not 0 <= d < 1e6
            for d, h, a in opts.values()
        ):
            raise ValueError("Invalid counts")


if __name__ == "__main__":
    for seed in (42, 7):
        base = combine(*read(seed))
        for mode in ("global1_3", "local1_3"):
            control = {
                p: compare(b, archive(p, seed), mode, 0) for p, b in base.items()
            }
            summary = report(control)
            print(
                seed,
                mode,
                summary["passed"],
                metrics(summary["all"]),
                metrics(summary["products"]["screw_bag"]),
                flush=True,
            )
        for restricted in (False, True):
            result = selected(seed, restricted)
            summary = report(result)
            print(
                seed, restricted, summary["passed"], metrics(summary["all"]), flush=True
            )
            for p, b in result.items():
                changed = [(k, v) for k, v in b.items() if v != base[p][k]]
                if changed:
                    print(p, metrics(summary["products"][p]), changed, flush=True)
