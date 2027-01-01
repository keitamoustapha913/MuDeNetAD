"""Audit predicted sizes independently from the measured pixel overlap."""

import base64
import gzip
import json
from pathlib import Path

from .live_evaluate import report
from .shared_extent import choose
from .shared_totals_report import summary
from .shared_windows_report import read, review


def load(seed):
    base, windows = read(seed)
    rows = {}
    archive = Path(f"shared_extent_{seed}.txt").read_bytes()
    for line in gzip.decompress(base64.b64decode(archive)).splitlines():
        p, s, images = json.loads(line)
        if p in rows or seed != s or images.keys() != base[p].keys():
            raise ValueError("Invalid collection")
        for key, (n, x, y) in images.items():
            if n != base[p][key][0] or any(not 0 <= h <= min(n, a) for h, a in (x, y)):
                raise ValueError("Invalid counts")
        rows[p] = images
    if rows.keys() != base.keys():
        raise ValueError("Incomplete coverage")
    return base, windows, rows


def replay(base, windows, rows, mode, control=False, sizes=None):
    result = {}
    for p, images in base.items():
        result[p] = {}
        for k, old in images.items():
            medium = windows[p][k][1].get("medium", [0, 0])
            learned = rows[p][k][1 + int(control)]
            choice = choose(
                old[2], medium[1], learned[1], mode, sizes[p] if sizes else None
            )
            result[p][k] = [
                old[0],
                *{"old": old[1:], "medium": medium, "learned": learned}[choice],
            ]
    return result


if __name__ == "__main__":
    import sys

    from .data import read as photo

    sizes = {
        root.name: photo(next((root / "train/good").glob("*.png"))).size // 3
        for root in map(Path, sys.argv[1:])
    }
    for seed in (42, 7):
        dataset = load(seed)
        ref = review(*dataset[:2], "medium", first=True)
        print(seed, "previous", summary(report(ref)["all"]))
        for mode in (
            "raw",
            "replace",
            "nearest",
            "expand",
            "direction",
            "contract",
            "broad",
            "single",
            "trim",
        ):
            for control in (False, True):
                stats = report(replay(*dataset, mode, control, sizes))
                print(
                    mode,
                    control,
                    summary(stats["all"]),
                    summary(stats["products"]["splicing_connectors"]),
                )
