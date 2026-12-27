"""Measure registered patch residuals and material changes on the previous replay."""

import json
import lzma
import sys
from pathlib import Path

from .intruder_results import describe, pooled, previous, read, update, validate


def baseline(seed):
    return update(
        previous(seed),
        read(Path("normal_parts_intruder.xz"))[seed],
        seed,
        "local_max_2+type+empty",
    )


def replay(rows, data, seed, keys):
    tracks = read(Path("normal_parts_mode_tracks.xz"))[seed]
    levels = read(Path("normal_parts_layer_extent.xz"))[seed]
    if data.keys() != tracks.keys() or data.keys() != levels.keys():
        raise ValueError("Different collection coverage")
    out = {n: r.copy() for n, r in rows.items()}
    for n, r in data.items():
        if rows[n].keys() != r["images"].keys():
            raise ValueError("Different photo coverage")
        for k, (truth, stats, opts) in r["images"].items():
            validate(rows[n][k], truth)
            if (
                "clear" in tracks[n]["images"][k][1]
                or "change" in levels[n]["images"][k][1]
            ):
                continue
            for key in keys.split("+"):
                if key in opts:
                    out[n][k] = [truth, *opts[key]]
                    validate(out[n][k], truth)
                    break
    return out


if __name__ == "__main__":
    path = Path("normal_parts_track_residual.xz")
    data = {} if len(sys.argv) > 1 else read(path)
    for seed in ("42", "7"):
        rows = baseline(seed)
        if len(sys.argv) > 1:
            data[seed] = read(Path(sys.argv[1]) / f"{seed}.xz")
        for keys in (
            "before",
            "1.5_2",
            "band_0.5",
            "band_0.5+1.5_2",
            "1.5_2+band_0.5",
            "known_band_0.5+1.5_2+band_0.5",
            "rotated+known_band_0.5+1.5_2+band_0.5",
            "rotated+known_band_0.7+1.5_2+band_0.7",
        ):
            new = replay(rows, data[seed], seed, keys)
            print(seed, keys, describe(pooled(new)), describe(new["juice_bottle"]))
    if len(sys.argv) > 1:
        with lzma.open(path, "wt") as f:
            json.dump(data, f, allow_nan=False)
