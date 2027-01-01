"""Recount all repaired masks against the original material review."""

import base64
import gzip
import json
from pathlib import Path

from moving_damage_report import corrected
from moving_damage_report import read as damage

from .shared_live_report import metrics, report


def read(seed):
    base = corrected(seed, *damage(seed), 4, 69)
    p, s, rows = json.loads(
        gzip.decompress(
            base64.b64decode(Path(f"shared_repair_{seed}.txt").read_bytes())
        )
    )
    if seed != s or rows.keys() != base[p].keys():
        raise ValueError("Missing photos")
    for k, (n, stats, opts) in rows.items():
        if n != base[p][k][0] or any(not 0 <= h <= min(n, a) for h, a in opts.values()):
            raise ValueError("Invalid counts")
        if opts["prior"][1] and [n, *opts["prior"]] != base[p][k]:
            raise ValueError("Prior changed")
    return base, p, rows


def replay(base, p, rows, kind, ratio, restore):
    out = {name: r.copy() for name, r in base.items()}
    for k, (n, stats, opts) in rows.items():
        if (
            stats.get("ratio", 0) > ratio
            and kind in stats
            and (not restore or sorted(stats[kind])[1] < 0.5)
        ):
            out[p][k] = [n, *opts[kind]]
    return out


if __name__ == "__main__":
    for s in (42, 7):
        d = read(s)
        for k, (n, stats, opts) in d[2].items():
            if "rough" in stats and (not k.startswith("log") or stats["ratio"] > 1):
                print(
                    k[:2] + k[-3:],
                    round(stats["ratio"], 2),
                    [round(v, 2) for v in stats["rough"]],
                    opts["rough"],
                    opts["guarded"],
                )
        for kind in ("rough", "guarded"):
            for ratio in (0, 0.8, 1):
                for restore in (False, True):
                    r = report(replay(*d, kind, ratio, restore))
                    print(s, kind, ratio, restore, metrics(r["products"][d[1]]))
