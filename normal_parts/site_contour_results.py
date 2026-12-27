"""Audit contour consistency on frozen mobile predictions from both runs."""

import numpy as np

from .site_contour import clear
from .site_pigment_results import audit, mobile, read
from .site_pigment_results import runs as prior


def inputs(n, rows):
    dense = read("extent_dense")[n]
    base = read("mobile_set")[n]
    peak = read("peak_set_full")[n][1]
    fine = read("site_fine")[n]["images"]
    micro = read("site_micro")[n]["images"]
    extent = read("mobile_extent")
    result = {}
    for s in rows:
        (other,) = rows.keys() - {s}
        extra = extent[s][n]["images"]
        if any(
            m.keys() != rows[s].keys() for m in (extra, peak, fine, micro, rows[other])
        ):
            raise ValueError("Different mobile photographs")
        evidence = {}
        for k, (_, _, area) in rows[s].items():
            length = any(
                area == dense[seed]["methods"]["length"][k][2] == base[seed][k][1][2]
                and not peak[k][1]["presence" + seed][2]
                for seed in rows
            )
            isolated = not rows[other][k][2] and area in (
                fine[k]["region" + s][1],
                micro[k]["low" + s][1],
            )
            evidence[k] = (extra[k][1][1], length, isolated)
        result[s] = evidence
    return result


def apply(rows, record, evidence, method="combined"):
    (total, accepted, shifted), scores = record
    if (
        not 0 <= shifted < accepted <= total
        or not scores.keys() == rows.keys() == evidence.keys()
    ):
        raise ValueError("Unverified or incomplete contour evidence")
    out = rows.copy()
    for k, (truth, _, area) in rows.items():
        score, strength = scores[k]
        extra, length, isolated = evidence[k]
        if not np.isfinite([score, strength, extra]).all() or strength < 0:
            raise ValueError("Invalid contour measurement")
        if area and clear(score, strength, extra, length, isolated, method):
            out[k] = [truth, 0, 0]
    return out


def runs(verbose=False):
    data = prior()
    out = {s: (d.copy(), a) for s, (d, a) in data.items()}
    archive = read("site_contour")
    if archive.keys() != mobile():
        raise ValueError("Different mobile collections")
    for n, records in archive.items():
        rows = {s: d[n] for s, (d, _) in data.items()}
        evidence = inputs(n, rows)
        for s, (d, a) in data.items():
            out[s][0][n] = apply(rows[s], records[s], evidence[s])
            if verbose:
                for method in (
                    "strength",
                    "unguarded",
                    "length",
                    "isolated",
                    "combined",
                ):
                    new = apply(rows[s], records[s], evidence[s], method)
                    print(
                        s,
                        method,
                        [
                            (round(score, 4), round(m, 4), x, b)
                            for name, g, (score, m, x, b, ok) in audit({**d, n: new})
                            if name == n
                        ],
                    )
                print(
                    "Changed", [k for k, v in out[s][0][n].items() if v != rows[s][k]]
                )
    return out


if __name__ == "__main__":
    for s, (d, _) in runs(verbose=True).items():
        print(s, sum(ok and n != "all" for n, g, (*_, ok) in audit(d)), "of 15")
        for n, g, (score, m, x, b, ok) in audit(d):
            if n == "all":
                print(s, g, round(score, 4), round(m, 4), x, b)
