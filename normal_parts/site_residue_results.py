"""Audit color-only and texture-aware proposals against the same prior."""

from .extent_mass_results import read
from .five_product_audit import audit
from .site_orbit_results import apply as orbit
from .site_orbit_results import current as prior


def current(seed):
    rows, areas = prior(seed)
    return orbit(rows, read("site_orbit"), seed), areas


def apply(rows, data, seed, method="agree", index=2, replace=False):
    if rows.keys() != data.keys():
        raise ValueError("Different products")
    out = {}
    for name, old in rows.items():
        updated = old.copy()
        if data[name].keys() != old.keys():
            raise ValueError("Different photos")
        for k, r in data[name].items():
            key = ("raw" if method.startswith("raw") else "") + seed
            if key not in r:
                continue
            if (
                method.endswith("agree")
                and key.replace(seed, "7" if seed == "42" else "42") not in r
            ):
                continue
            h, p = r[key][index]
            if not old[k][2] or (replace and p < old[k][2]):
                updated[k] = [old[k][0], h, p]
        out[name] = updated
    return out


def compare(data, runs):
    for s, old in runs.items():
        for method in ("raw", "rawagree", "single", "agree"):
            for idx in (1, 2, 3):
                for replace in (False, True):
                    rows = apply(old, data, s, method, idx, replace)
                    print(
                        s,
                        method,
                        idx,
                        replace,
                        [
                            (round(score, 2), round(m, 2), x, a)
                            for n, g, (score, m, x, a, ok) in audit(rows)
                            if n == "all"
                        ],
                    )


def resolve(rows, other, data, seed, cutoff=1.5, factor=4):
    from .site_residue import choose

    if rows.keys() != other.keys() or rows.keys() != data.keys():
        raise ValueError("Different products")
    out = {}
    for name, old in rows.items():
        if old.keys() != other[name].keys() or old.keys() != data[name].keys():
            raise ValueError("Different photos")
        updated = old.copy()
        for k, (t, _, p) in old.items():
            alt = other[name][k]
            if alt[0] != t:
                raise ValueError("Different annotations")
            r = data[name][k]
            action = choose(p, alt[2], r, cutoff, factor)
            if action == "spot":
                updated[k] = [t, *r["raw" + seed][1]]
            elif action == "other":
                updated[k] = alt
        out[name] = updated
    return out


if __name__ == "__main__":
    data = read("site_residue")
    runs = {s: current(s)[0] for s in ("42", "7")}
    compare(data, runs)
    for s, other in (("42", "7"), ("7", "42")):
        empty = {n: {key: {} for key in r} for n, r in data.items()}
        for n, g, (score, m, x, a, ok) in audit(resolve(runs[s], runs[other], empty, s)):
            if n == "all":
                print(s, "size only", g, round(score, 2), round(m, 2), x, a)
        for cut, factor in ((1.5, float("inf")), (1, 4), (1.5, 4)):
            rows = resolve(runs[s], runs[other], data, s, cut, factor)
            for n, g, (score, m, x, a, ok) in audit(rows):
                if n == "all" or (cut == 1.5 and factor == 4):
                    print(s, cut, factor, n, g, round(score, 2), round(m, 2), x, a)
