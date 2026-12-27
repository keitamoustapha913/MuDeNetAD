"""Audit surviving mobile contour candidates with independent source counts."""

from .site_length_results import audit, mobile, read
from .site_length_results import runs as prior
from .site_polish import choose
from .verified_pair_results import validate


def sources(rows, seed, n):
    residue = read("mobile_residue")[seed][n]
    copy = read("mobile_copy")[seed][n]["images"]
    selected = {}
    for k, (_, _, area) in rows.items():
        if not area:
            continue
        masks = residue.get("images", residue)[k][1]
        opts = copy[k][2]
        for name, pair in (
            ("net", masks.get("net")),
            ("closed", masks.get("closed")),
            ("hull", opts["2"][3]),
            ("copy", opts["1"][1]),
        ):
            if pair and pair[1] == area:
                selected[k] = name
                break
    return selected


def apply(rows, records, selected, method="combined"):
    if selected.keys() != records.keys():
        raise ValueError("Incomplete contour archive")
    out = rows.copy()
    for k, (truth, source, opts) in records.items():
        if source != selected[k] or rows[k] != [truth, *opts["before"]]:
            raise ValueError("Different input prediction")
        for pair in opts.values():
            validate([truth, *pair], truth)
        choice = choose({name: p[1] for name, p in opts.items()}, source, method)
        out[k] = [truth, *opts[choice]]
    return out


def runs():
    data = read("site_polish")
    result = {}
    for s, (d, a) in prior().items():
        if data[s].keys() != mobile():
            raise ValueError("Different mobile collections")
        new = d.copy()
        for n, r in data[s].items():
            new[n] = apply(d[n], r, sources(d[n], s, n))
        result[s] = (new, a)
    return result


if __name__ == "__main__":
    data = read("site_polish")
    for s, (d, a) in prior().items():
        for n in mobile():
            selected = sources(d[n], s, n)
            for method in (
                "before",
                "neural",
                "colour",
                "guided",
                "clipped",
                "vote",
                "original",
                "combined",
            ):
                rows = apply(d[n], data[s][n], selected, method)
                print(
                    s,
                    method,
                    [
                        (round(score, 3), round(m, 3), x, b)
                        for name, g, (score, m, x, b, ok) in audit({**d, n: rows})
                        if name == n
                    ],
                )
