"""Audit nearest-feature confirmation for two independent shared network pairs."""

import argparse
import json
import lzma
from pathlib import Path

import numpy as np

from .familiar import accept, limits
from .flank_pair_results import replay as paired
from .flank_results import previous, read


def eligible(record):
    return {k for k, (_, r, p) in record["images"].items() if max(r) > 1 and p[1][1]}


def replay(rows, records, data, mode="nearby"):
    proposals = paired(rows, records, "either")
    if data.keys() != {n for n, r in records.items() if eligible(r)}:
        raise ValueError("Different eligible collections")
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        if eligible(records[n]) != r["images"].keys():
            raise ValueError("Different eligible images")
        cut = limits(r["cal"])
        for k, d in r["images"].items():
            if len(d) != 2 or not np.isfinite(d).all() or min(d) < 0:
                raise ValueError("Invalid feature distance")
            if accept(d, cut, mode):
                out[n][k] = proposals[n][k]
    return out


def current(seed):
    name = {"42": "pair", "7": "fresh"}[seed]
    return replay(
        previous(seed),
        read(Path(f"normal_parts_flank_{name}.xz")),
        read(Path("normal_parts_familiar.xz"))[name],
    )


if __name__ == "__main__":
    from .five_product_audit import audit

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path)
    parser.add_argument("--peer", action="store_true")
    args = parser.parse_args()
    path = Path(
        "normal_parts_familiar_peer.xz" if args.peer else "normal_parts_familiar.xz"
    )
    archive = {} if args.folder is not None else read(path)
    for seed in ("42", "7"):
        rows = previous(seed)
        for name in ("pair", "fresh"):
            records = read(Path(f"normal_parts_flank_{name}.xz"))
            if args.folder is not None:
                archive[name] = {
                    n: read(args.folder / f"{name}_{n}.xz")
                    for n, r in records.items()
                    if eligible(r)
                }
            for mode in ("either", "fixed", "nearby"):
                out = replay(rows, records, archive[name], mode)
                print(
                    seed,
                    name,
                    mode,
                    [
                        (n, k, v)
                        for n, d in out.items()
                        for k, v in d.items()
                        if rows[n][k] != v
                    ],
                )
                for n, g, result in audit(out):
                    if (
                        n == "all"
                        or not result[-1]
                        or (out[n] != rows[n] and mode == "nearby")
                    ):
                        print(n, g, result)
    if args.folder is not None:
        with lzma.open(path, "wt") as f:
            json.dump(archive, f, allow_nan=False)
