"""Compare pooled and region-specific training on simulated additions."""

import base64
import gzip
import json
from pathlib import Path

from .shared_density_report import check
from .shared_patchwork import choose, select
from .shared_pose_report import apply
from .shared_recolor_report import load, metrics, report
from .shared_recolor_report import selected as previous


def data(seed):
    base = previous(seed)
    (p,) = [k for k, v in load(seed)[1].items() if v == "mixture"]
    rows = {k: [v[0], {}] for k, v in base[p].items()}
    for mode in ("", "local_", "palette_", "shadow_"):
        source = 42 if mode == "shadow_" else seed
        path = Path(f"shared_patchwork_{mode}{source}.txt")
        name, s, opts = json.loads(gzip.decompress(base64.b64decode(path.read_bytes())))
        if (name, s) != (p, source):
            raise ValueError("Unexpected archive")
        check(base[p], opts)
        for k, (_, o) in opts.items():
            rows[k][1].update({mode + key: v for key, v in o.items()})
    return base, p, rows


def selected(seed):
    return apply(*data(seed), select)


if __name__ == "__main__":
    for s in (42, 7):
        b, p, rows = data(s)
        for label, policy in (
            (
                "pooled",
                lambda a, o: choose(a, {k: v for k, v in o.items() if k[0].isdigit()}),
            ),
            ("local", lambda a, o: select(a, o, True, False, False)),
            ("palette", lambda a, o: select(a, o, False, True, False)),
            ("both", lambda a, o: select(a, o, True, True, False)),
            ("selected", select),
        ):
            d = apply(b, p, rows, policy)
            r = report(d)
            print(s, label, metrics(r["products"][p]), metrics(r["all"]), r["passed"])
        print(
            "Logical changes",
            [k for k, v in d[p].items() if v != b[p][k] and k.startswith("logical")],
        )
