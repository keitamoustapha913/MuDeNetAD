"""Audit material and neural surface choices on the complete five-product record."""

from pathlib import Path

from .extent_mass_results import read
from .five_product_audit import audit
from .imprint_results import inspect
from .patch_balance_results import read as archive
from .site_liquid import choose
from .site_print_results import alignment
from .site_turn_results import runs as prior
from .tint_results import compare
from .variant_residual_results import options


def apply(rows, banks, tints, surfaces, prints, mode="balanced"):
    active = {n for n, b in banks.items() if b}
    if (
        banks.keys() != rows.keys()
        or surfaces.keys() != rows.keys()
        or any(r.keys() != active for r in (tints, prints))
    ):
        raise ValueError("Different eligible collections")
    result = {n: r.copy() for n, r in rows.items()}
    for n in active:
        tint = tints[n]
        surface = surfaces[n]["grouped"]
        local = prints[n]["rotate"]
        compare(rows[n], tint)
        options(rows[n], surface)
        inspect(local, rows[n])
        ref, queries = alignment(banks[n], rows[n])
        for k, score in zip(banks[n]["keys"], queries, strict=True):
            t, ratios, h, p = local["images"][k]
            colors = tint["images"][k][1]
            pixels = surface["images"][k][1]
            key = choose(
                rows[n][k][2],
                ratios,
                score[2],
                ref[:, 2].max(),
                colors.keys(),
                {j: v[1] for j, v in pixels.items()},
                p,
                tint["limits"]["max"][0],
                mode,
            )
            if key:
                result[n][k] = [
                    t,
                    *{**pixels, **colors, "clear": [0, 0], "print": [h, p]}[key],
                ]
    return result


def records():
    return [
        archive(Path(f"normal_parts_{f}_results.json.xz"))
        for f in ("tint", "variant_residual", "imprint")
    ]


def runs():
    banks = read("site_anchor")
    data = records()
    return {
        s: (apply(d, banks, *(r[s] for r in data)), a) for s, (d, a) in prior().items()
    }


if __name__ == "__main__":
    banks = read("site_anchor")
    data = records()
    for s, (d, _) in prior().items():
        for mode in ("tint", "pixel", "clear", "wide", "balanced"):
            rows = apply(d, banks, *(r[s] for r in data), mode)
            for n, g, (score, m, x, b, ok) in audit(rows):
                if n in data[0][s] or (n == "all" and mode == "balanced"):
                    print(s, mode, n, g, round(score, 4), round(m, 4), x, b)
            if mode == "balanced":
                print(sum(ok and n != "all" for n, g, (*_, ok) in audit(rows)), "of 15")
                for n in data[0][s]:
                    for k, v in rows[n].items():
                        if v != d[n][k] and (
                            not v[1] or sum(d[n][k][::2]) - 2 * d[n][k][1] > 15000
                        ):
                            print(k, d[n][k], v)
