"""Recount insertion masks against the extension review."""

import base64
import gzip
import json
from pathlib import Path

from .shared_density_report import check
from .shared_live_report import load, metrics, report
from .shared_pose_report import apply
from .shared_site_code_report import combined


def data(seed, matched=False):
    prefix = "" if matched else "control_"
    base = combined(seed)
    p, s, rows = json.loads(
        gzip.decompress(
            base64.b64decode(Path(f"shared_insert_{prefix}{seed}.txt").read_bytes())
        )
    )
    if s != seed or {
        name for name, route in load(seed)[1].items() if route == "array"
    } != {p}:
        raise ValueError("Unexpected seed or product")
    check(base[p], rows)
    return base, p, rows


def merged(seed):
    base, p, rows = data(seed)
    q, _, more = json.loads(
        gzip.decompress(base64.b64decode(Path("shared_explain.txt").read_bytes()))
    )
    if q != p:
        raise ValueError("Unexpected product")
    check(base[p], more)
    for k, (_, opts) in rows.items():
        opts.update(more[k][1])
    return base, p, rows


def selected(seed):
    from .shared_explain import choose

    return apply(*merged(seed), choose)


if __name__ == "__main__":
    for seed in (42, 7):
        b, p, r = merged(seed)
        from .shared_explain import choose

        for label, source, policy in [
            (
                "extra smooth donors",
                data(seed, True),
                lambda prior, o: (
                    "1_25" if prior < 2 * o.get("1_25", (0, 0))[1] else None
                ),
            ),
            (
                "probability sum",
                (b, p, r),
                lambda prior, o: (
                    "1_25" if prior < 2 * o.get("1_25", (0, 0))[1] else None
                ),
            ),
            (
                "template",
                (b, p, r),
                lambda prior, o: choose(
                    prior, {k: v for k, v in o.items() if k in ("piece", "hull")}
                ),
            ),
            (
                "neural and growth",
                (b, p, r),
                lambda prior, o: choose(
                    prior, {k: v for k, v in o.items() if k != "hull"}
                ),
            ),
        ]:
            stats = report(apply(*source, policy))
            print(seed, label, metrics(stats["products"][p]))
        out = selected(seed)
        stats = report(out)
        print(
            seed, stats["passed"], metrics(stats["all"]), metrics(stats["products"][p])
        )
        print([(k[:2] + k[-3:], v) for k, v in out[p].items() if v != b[p][k]])
