"""Replay synthetic-surface models with the stationary inventory check."""

from pathlib import Path

from .patch_balance_results import read as report
from .site_surface import reliable, select
from .site_tip_results import audit, read
from .site_tip_results import runs as prior


def sources():
    return (
        read("site_tip"),
        report(Path("normal_parts_insert_outline_results.json.xz")),
        report(Path("normal_parts_calibrated_insert.json.xz")),
    )


def apply(rows, data, seed, method="full"):
    tips, outline, narrow = data
    if rows.keys() != tips.keys():
        raise ValueError("Different collections")
    result = {n: r.copy() for n, r in rows.items()}
    for n, r in tips.items():
        if r is None:
            continue
        area, items = r
        a, b = outline[seed]["images"], narrow[seed]["images"]
        if not rows[n].keys() == items.keys() == a.keys() == b.keys():
            raise ValueError("Different photos")
        for k, rec in items.items():
            t, _, size = rows[n][k]
            if t != a[k][0] or t != b[k][0]:
                raise ValueError("Different annotations")
            x, y = a[k][1], b[k][1]
            choice = select(
                size,
                area,
                rec is not None
                and (method == "unchecked" or reliable(narrow[seed]["limits"])),
                {j: v[1] for j, v in x.items()},
                {j: v[1] for j, v in y.items()},
                "full" if method == "unchecked" else method,
            )
            if choice == "clear":
                result[n][k] = [t, 0, 0]
            elif choice is not None:
                result[n][k] = [t, *(y if choice == "fixed_7" else x)[choice]]
    return result


def runs():
    data = sources()
    return {s: (apply(d, data, s), a) for s, (d, a) in prior().items()}


if __name__ == "__main__":
    data = sources()
    for s, (d, _) in prior().items():
        for method in ("raw", "prefer", "unprotected", "protected", "full"):
            rows = apply(d, data, s, method)
            for n, g, (score, m, x, b, ok) in audit(rows):
                if (
                    data[0].get(n) and (method == "full" or g.startswith("structural"))
                ) or (n == "all" and method == "full"):
                    print(s, method, n, g, round(score, 3), round(m, 3), x, b)
            if method == "full":
                print(sum(ok and n != "all" for n, g, (*_, ok) in audit(rows)), "of 15")

        # Change only the narrow model while holding the upstream seed fixed.
        stress = (*data[:2], {s: data[2]["13"]})
        for method in ("unchecked", "full"):
            rows = apply(d, stress, s, method)
            for n, g, (score, m, x, b, ok) in audit(rows):
                if data[0].get(n) and g == "structural_anomalies":
                    print(
                        s,
                        "narrow seed 13",
                        method,
                        n,
                        round(score, 3),
                        round(m, 3),
                        x,
                        b,
                    )
