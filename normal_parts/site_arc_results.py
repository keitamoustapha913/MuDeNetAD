"""Compare fine bend predictions before fitting substantial partial losses."""

from .extent_mass_results import read
from .five_product_audit import audit
from .site_arc import confirmed
from .site_fracture_results import apply as fracture
from .site_fracture_results import prior, sources


def models():
    return read("site_bend_only_fine"), read("site_bend_fine"), read("site_tip")


def apply(rows, data, seed, method="confirmed"):
    bend, mixed, tips = data
    if not rows.keys() == bend.keys() == mixed.keys() == tips.keys():
        raise ValueError("Different collections")
    result = {n: r.copy() for n, r in rows.items()}
    for n, r in bend.items():
        if r is None:
            continue
        area, items = tips[n]
        if (
            not rows[n].keys()
            == r["rows"].keys()
            == mixed[n]["rows"].keys()
            == items.keys()
        ):
            raise ValueError("Different photos")
        for k, (truth, _, size) in rows[n].items():
            if items[k] is None:
                continue
            opts = []
            for model in (r, mixed[n]):
                v = model["rows"][k].get(seed)
                opts.append(
                    v[2]
                    if v and seed in model["limits"] and v[0] > model["limits"][seed]
                    else [0, 0]
                )
            pick = opts[int(method == "mixed")]
            if method == "confirmed" and not confirmed(
                size, area, [x[1] for x in opts]
            ):
                continue
            if pick[1]:
                result[n][k] = [truth, *pick]
    return result


def runs():
    data = models()
    cuts = sources()
    return {
        s: (fracture(apply(d, data, s), cuts, s), a) for s, (d, a) in prior().items()
    }


if __name__ == "__main__":
    data = models()
    cuts = sources()
    for s, (d, _) in prior().items():
        for method in ("mixed", "bend", "confirmed"):
            rows = fracture(apply(d, data, s, method), cuts, s)
            for n, g, (score, m, x, b, ok) in audit(rows):
                if (
                    data[0].get(n) and (method == "confirmed" or g.startswith("s"))
                ) or (n == "all" and method == "confirmed"):
                    print(s, method, n, g, round(score, 3), round(m, 3), x, b)
            print(sum(ok and n != "all" for n, g, (*_, ok) in audit(rows)), "of 15")
