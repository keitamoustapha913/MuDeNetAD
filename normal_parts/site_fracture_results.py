"""Check cut direction, support and minimum missing area."""

from pathlib import Path

from .extent_mass_results import read
from .five_product_audit import audit
from .patch_balance_results import read as report
from .site_fracture import KEY, select
from .site_surface_results import runs as prior


def sources():
    return read("site_tip"), report(Path("normal_parts_cut_shape_results.json.xz"))


def apply(rows, data, seed, key=KEY, fraction=0.2):
    routes, archive = data
    if rows.keys() != routes.keys():
        raise ValueError("Different collections")
    result = {n: r.copy() for n, r in rows.items()}
    for n, r in routes.items():
        if r is None:
            continue
        model = archive[seed]
        if rows[n].keys() != model["images"].keys():
            raise ValueError("Different photos")
        for k, (truth, opts) in model["images"].items():
            if truth != rows[n][k][0]:
                raise ValueError("Different masks")
            if key in opts and select(opts[key][1], model["limits"]["area"], fraction):
                result[n][k] = [truth, *opts[key]]
    return result


def runs():
    data = sources()
    return {s: (apply(d, data, s), a) for s, (d, a) in prior().items()}


if __name__ == "__main__":
    data = sources()
    for s, (d, _) in prior().items():
        for key, fraction in (
            ("0.0_1", 0.2),
            ("0.15_3", 0.2),
            (KEY, 0),
            (KEY, 0.15),
            (KEY, 0.25),
            (KEY, 0.2),
        ):
            rows = apply(d, data, s, key, fraction)
            for n, g, (score, m, x, b, ok) in audit(rows):
                if data[0].get(n) and (
                    g.startswith("s") or (key == KEY and fraction == 0.2)
                ):
                    print(s, key, fraction, n, g, round(score, 3), round(m, 3), x, b)
