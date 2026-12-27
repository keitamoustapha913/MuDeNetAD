"""Recount foreign object outlines and warnings from unexplained textures."""

from .mobile_fragment import limits_from
from .mobile_fragment_results import replay
from .motif_zoom_results import compare
from .site_fragment import enlarged, leftover, limits
from .site_liquid_results import runs as prior
from .site_unexplained_results import audit, mobile, read


def apply(rows, eligible, scales, zooms, fragments, mode="combined"):
    if (
        not scales.keys() == zooms.keys() == fragments.keys() == eligible
        or not eligible <= rows.keys()
    ):
        raise ValueError("Different mobile collections")
    compare(rows, zooms, "before")
    replay(rows, fragments, "before")
    out = {n: d.copy() for n, d in rows.items()}
    for n in eligible:
        a, b = zooms[n], fragments[n]
        reference = limits(scales[n])
        if [x[0] for x in scales[n]] != a["cal"]:
            raise ValueError("Different validation scores")
        residual = limits_from(b["cal"], b["radius"])
        for k, (truth, score, scale, opts) in a["images"].items():
            area = rows[n][k][2]
            key = enlarged(
                score,
                scale,
                area,
                opts["learned"][1],
                opts["expanded"][1],
                reference,
                mode,
            )
            if not key:
                _, stats, opts = b["images"][k]
                key = leftover(stats, residual, area, mode)
            if key and opts[key][1]:
                out[n][k] = [truth, *opts[key]]
    return out


def runs():
    a, b = read("motif_zoom"), read("mobile_fragment")
    scales = read("site_fragment")
    return {
        s: (apply(d, mobile(), scales, a[s], b[s]), areas)
        for s, (d, areas) in prior().items()
    }


if __name__ == "__main__":
    a, b = read("motif_zoom"), read("mobile_fragment")
    scales = read("site_fragment")
    for s, (d, _) in prior().items():
        for mode in (
            "fixed",
            "learned",
            "strict",
            "no_scale",
            "median",
            "zoom",
            "fragment",
            "raw",
            "padded",
            "narrow",
            "broad",
            "combined",
        ):
            rows = apply(d, mobile(), scales, a[s], b[s], mode)
            for n, g, (score, m, x, bad, ok) in audit(rows):
                if (
                    n in scales
                    and (g.startswith("s") or mode in ("no_scale", "combined"))
                ) or (n == "all" and mode == "combined"):
                    print(s, mode, n, g, round(score, 4), round(m, 4), x, bad)
            if mode == "combined":
                print(sum(ok and n != "all" for n, g, (*_, ok) in audit(rows)), "of 15")
                for n in scales:
                    for k, v in rows[n].items():
                        if v != d[n][k]:
                            print(k, d[n][k], v)
