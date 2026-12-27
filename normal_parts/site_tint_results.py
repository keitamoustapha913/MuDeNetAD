"""Compare replacement policies on all five normal-only collections."""

from .extent_mass_results import read
from .five_product_audit import audit
from .site_piece_results import apply as piece
from .site_piece_results import runs as prior
from .site_route import candidate
from .site_tint import select


def runs():
    shapes = read("site_piece")
    data = read("colour_support")
    routes = read("site_set")
    return {
        s: (piece(apply(d, data, routes, s), shapes), a)
        for s, (d, a) in prior().items()
    }


def apply(rows, data, routes, seed, method="joint"):
    if data.keys() != rows.keys() or routes.keys() != rows.keys():
        raise ValueError("Different products")
    out = {}
    for name, (limits, items) in data.items():
        updated = rows[name].copy()
        if updated.keys() != items.keys():
            raise ValueError("Different photos")
        info = routes[name][0]
        repeated = (
            candidate(
                info["separation"], info.get("validation", 0), info.get("stable", 0)
            )
            != "spatial"
        )
        for k, (t, opts) in items.items():
            if updated[k][0] != t:
                raise ValueError("Different annotations")
            sizes = {m: v[0][1] for m, v in opts.items()}
            key = select(limits, sizes, updated[k][2], seed, repeated, method)
            if key:
                m, j = key
                updated[k] = [t, *opts[m][j]]
        out[name] = updated
    return out


if __name__ == "__main__":
    data = read("colour_support")
    routes = read("site_set")
    shapes = read("site_piece")
    for s, (old, _) in prior().items():
        for method in ("blank", "everywhere", "distance", "network", "joint"):
            rows = piece(apply(old, data, routes, s, method), shapes)
            for n, g, (score, m, x, a, ok) in audit(rows):
                if n == "all" or method == "joint":
                    print(s, method, n, g, round(score, 2), round(m, 2), x, a)
