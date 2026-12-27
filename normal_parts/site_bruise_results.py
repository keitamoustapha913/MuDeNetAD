"""Replay learned surface warnings only on empty material-route masks."""

from .site_cover_results import audit, read, validate
from .site_cover_results import runs as prior


def apply(rows, controls, guard=True):
    raw, filtered = controls
    if any(c.keys() != rows.keys() for c in controls):
        raise ValueError("Missing surface observations")
    out = rows.copy()
    for k, (truth, _, size) in rows.items():
        validate(rows[k], truth)
        for c in controls:
            validate(c[k], truth)
        if any(a > b for a, b in zip(filtered[k], raw[k], strict=True)):
            raise ValueError("Confidence filter added pixels")
        if not size:
            out[k] = filtered[k] if guard else raw[k]
    return out


def runs(verbose=False):
    data = read("site_bruise")
    if data.keys() != {n for n, r in read("site_outlier").items() if r}:
        raise ValueError("Different material route")
    result = {}
    for s, (d, a) in prior().items():
        new = d.copy()
        for n, records in data.items():
            new[n] = apply(d[n], records[s])
            if verbose:
                for label, r in (
                    ("before", d[n]),
                    ("unguarded", apply(d[n], records[s], False)),
                    ("filtered", new[n]),
                ):
                    print(
                        s,
                        label,
                        [
                            (name, g, round(score, 4), round(m, 4), x, b)
                            for name, g, (score, m, x, b, ok) in audit({**d, n: r})
                            if name in (n, "all")
                        ],
                    )
                print(s, n, [(k, v) for k, v in new[n].items() if d[n][k] != v])
        result[s] = (new, a)
    return result


if __name__ == "__main__":
    import sys
    from pathlib import Path

    import cv2 as cv

    from .site_audit import check

    cv.setNumThreads(1)
    results = runs(True)
    for s, (d, _) in results.items():
        print(s, sum(ok and n != "all" for n, g, (*_, ok) in audit(d)), "of 15")
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])
