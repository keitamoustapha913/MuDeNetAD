"""Recount aligned reconstruction and raw-resolution material predictions."""

from .shared_break_report import read as unaligned
from .shared_face_report import archive
from .shared_live_report import metrics, report


def read(seed):
    base, control = unaligned(seed)
    p, rows = archive("cell_detail", seed)
    if control[p] is None or rows.keys() != base[p].keys():
        raise ValueError("Different collection")
    for k, (n, opts) in rows.items():
        if n != base[p][k][0] or any(not 0 <= h <= min(n, a) for h, a in opts.values()):
            raise ValueError("Invalid overlap")
    return base, p, rows


def replay(base, p, rows, fragment="decode", color="net"):
    out = {name: r.copy() for name, r in base.items()}
    for k, (n, opts) in rows.items():
        for key in (fragment, color):
            if key in opts:
                out[p][k] = [n, *opts[key]]
                break
    return out


def selected(seed, data):
    from .shared_cell_detail import choose
    from .shared_live_report import load

    base, p, rows = data
    original, routes = load(seed)
    if routes[p] != "array":
        raise ValueError("Different route")
    out = {name: r.copy() for name, r in base.items()}
    for k, (n, opts) in rows.items():
        prior = original[p][k]
        key = choose({name: a for name, (_, a) in opts.items()}, prior[2])
        out[p][k] = [n, *opts[key]] if key else prior
    return out


if __name__ == "__main__":
    for s in (42, 7):
        d = read(s)
        p = d[1]
        for fragment in (None, "template", "decode"):
            for color in (None, "rare", "net", "wide", "strict"):
                stats = report(replay(*d, fragment, color))
                print(s, fragment, color, metrics(stats["products"][p]))
        final = report(selected(s, d))
        print(
            s,
            "selected",
            final["passed"],
            metrics(final["products"][p]),
            metrics(final["all"]),
        )
