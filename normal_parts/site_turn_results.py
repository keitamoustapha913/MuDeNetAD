"""Measure rotated footprints against the prior aligned print predictions."""

from pathlib import Path

from .extent_mass_results import read
from .five_product_audit import audit
from .patch_balance_results import read as archive
from .site_print_results import alignment
from .site_print_results import runs as prior
from .site_turn import choose
from .spin_results import inspect


def apply(rows, banks, records, mode="confirmed"):
    if rows.keys() != banks.keys() or records.keys() != {
        n for n, b in banks.items() if b
    }:
        raise ValueError("Different eligible collections")
    result = {n: r.copy() for n, r in rows.items()}
    for n, versions in records.items():
        b = banks[n]
        r = versions["single" if mode == "single" else "alternative"]
        inspect(r, rows[n])
        ref, queries = alignment(b, rows[n])
        for k, score in zip(b["keys"], queries, strict=True):
            t, masks = r["images"][k]
            key = choose(ref, score, mode)
            if key in masks:
                result[n][k] = [t, *masks[key]]
    return result


def runs():
    banks = read("site_anchor")
    data = archive(Path("normal_parts_spin_results.json.xz"))
    return {s: (apply(d, banks, data[s]), a) for s, (d, a) in prior().items()}


if __name__ == "__main__":
    banks = read("site_anchor")
    data = archive(Path("normal_parts_spin_results.json.xz"))
    for s, (d, _) in prior().items():
        for mode in ("single", "alternative", "confirmed"):
            rows = apply(d, banks, data[s], mode)
            for n, g, (score, m, x, b, ok) in audit(rows):
                if n in data[s] or (n == "all" and mode == "confirmed"):
                    print(s, mode, n, g, round(score, 3), round(m, 3), x, b)
            if mode == "confirmed":
                print(sum(ok and n != "all" for n, g, (*_, ok) in audit(rows)), "of 15")
                for n, r in rows.items():
                    for k, v in r.items():
                        if v != d[n][k]:
                            print(k, d[n][k], v)
