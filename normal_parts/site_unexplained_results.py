"""Audit the replacement of small alarms with unexplained texture."""

from .extent_mass_results import read
from .five_product_audit import audit
from .site_border_results import runs as prior
from .site_route import candidate
from .site_unexplained import select


def mobile():
    info = read("site_set")
    return {
        n
        for n, (r, *_) in info.items()
        if candidate(r["separation"], r.get("validation", 0), r.get("stable", 0))
        == "mobile"
    }


def apply(rows, data, eligible, method="supported"):
    if data.keys() != eligible or not eligible <= rows.keys():
        raise ValueError("Different mobile collections")
    result = {n: r.copy() for n, r in rows.items()}
    for n, r in data.items():
        if rows[n].keys() != r["images"].keys():
            raise ValueError("Different photos")
        for k, (truth, opts) in r["images"].items():
            if truth != rows[n][k][0]:
                raise ValueError("Different annotations")
            key = select({j: v[1] for j, v in opts.items()}, rows[n][k][2], method)
            if key is not None:
                result[n][k] = [truth, *opts[key]]
    return result


def runs():
    data = read("mobile_residue")
    eligible = mobile()
    return {s: (apply(d, data[s], eligible), a) for s, (d, a) in prior().items()}


if __name__ == "__main__":
    data = read("mobile_residue")
    eligible = mobile()
    for s, (d, _) in prior().items():
        for method in ("local", "blank", "larger", "hull", "supported"):
            rows = apply(d, data[s], eligible, method)
            for n, g, (score, m, x, b, ok) in audit(rows):
                if (n in eligible and (method == "supported" or g.startswith("s"))) or (
                    n == "all" and method == "supported"
                ):
                    print(s, method, n, g, round(score, 3), round(m, 3), x, b)
            if method == "supported":
                print(sum(ok and n != "all" for n, g, (*_, ok) in audit(rows)), "of 15")
                for n in eligible:
                    print(
                        "Changed",
                        sum(v != d[n][k] for k, v in rows[n].items()),
                        "logical",
                        sum(
                            v != d[n][k]
                            for k, v in rows[n].items()
                            if k.startswith("logical")
                        ),
                    )
