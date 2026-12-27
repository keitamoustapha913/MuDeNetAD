"""Evaluate calibrated endpoint replacement and color protection."""

from pathlib import Path

from .patch_balance_results import read as report
from .site_endpoint import select
from .site_metal_results import runs as prior
from .site_unexplained_results import audit, mobile, read


def sources():
    return (
        mobile(),
        read("mobile_tip"),
        report(Path("normal_parts_color_distance_results.json.xz")),
    )


def apply(rows, data, seed, method="both"):
    eligible, tips, colors = data
    if tips[seed].keys() != eligible or not eligible <= rows.keys():
        raise ValueError("Different mobile collections")
    result = {n: r.copy() for n, r in rows.items()}
    for n in eligible:
        model = tips[seed][n]
        color = colors[n]["core"]["images"]
        if not rows[n].keys() == model["images"].keys() == color.keys():
            raise ValueError("Different photos")
        for k, (truth, stats, opts) in model["images"].items():
            if truth != rows[n][k][0] or truth != color[k][0]:
                raise ValueError("Different annotations")
            if not opts:
                continue
            key = select(
                stats,
                model["limit"],
                model["tolerance"],
                model["expected"][0],
                model["half_length"],
                opts["box"][1],
                rows[n][k][2],
                color[k][1].get("quarter", [0, 0])[1],
                method,
            )
            if key:
                result[n][k] = [truth, *opts[key]]
    return result


def runs():
    data = sources()
    return {s: (apply(d, data, s), a) for s, (d, a) in prior().items()}


if __name__ == "__main__":
    data = sources()
    for s, (d, _) in prior().items():
        for method in (
            "blank",
            "all",
            "local",
            "color",
            "light",
            "circle",
            "both_ends",
            "both",
        ):
            rows = apply(d, data, s, method)
            for n, g, (score, m, x, b, ok) in audit(rows):
                if (n in data[0] and (g.startswith("s") or method == "both")) or (
                    n == "all" and method == "both"
                ):
                    print(s, method, n, g, round(score, 3), round(m, 3), x, b)
            if method == "both":
                print(sum(ok and n != "all" for n, g, (*_, ok) in audit(rows)), "of 15")
                for n in data[0]:
                    for k, v in rows[n].items():
                        if v != d[n][k]:
                            print(k, d[n][k], v)
