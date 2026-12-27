"""Recompute the effect of one shared CNN from saved per-image proposals."""

import argparse
import json
import lzma
from pathlib import Path

from .blemish_results import baseline, compare, read, validate
from .flank import accept, limits


def previous(seed):
    return compare(
        baseline(seed),
        read(Path("normal_parts_blemish.xz"))[seed],
        read(Path("normal_parts_dispersion.xz"))[seed],
    )


def replay(rows, data, mode="mass"):
    if rows.keys() != data.keys():
        raise ValueError("Different products")
    out = {}
    for n, old in rows.items():
        images = data[n]["images"]
        if old.keys() != images.keys():
            raise ValueError("Different photos")
        cutoffs = limits(data[n]["cal"])
        out[n] = old.copy()
        for k, (truth, hit, pred, stats) in images.items():
            validate(old[k], truth)
            validate([truth, hit, pred], truth)
            if accept(stats, cutoffs, old[k][2], mode):
                out[n][k] = [truth, hit, pred]
    return out


def coverage(rows, result):
    """Diagnostic upper bound when only one region per empty image is available."""
    empty = overlap = total_good = 0
    best_sum = 0.0
    for k, (truth, hit, pred, _) in result["images"].items():
        if rows[k][2]:
            continue
        if not truth:
            total_good += pred > 0
        else:
            empty += 1
            overlap += hit > 0
            best_sum += 200 * hit / (truth + pred)
    return {
        "empty_defects": empty,
        "possible_recoveries": overlap,
        "mean_dice": round(best_sum / max(1, empty), 2),
        "good_proposals": total_good,
    }


def structural_bound(rows, data):
    """Best possible gain in mean damage Dice from these empty-mask proposals."""
    count = empty = overlaps = 0
    gain = 0.0
    for name, old in rows.items():
        for key, (truth, _, area) in old.items():
            if not key.startswith("structural_anomalies/"):
                continue
            count += 1
            if area:
                continue
            empty += 1
            _, hit, pred, _ = data[name]["images"][key]
            overlaps += hit > 0
            gain += 200 * hit / (truth + pred)
    return empty, overlaps, gain / count


if __name__ == "__main__":
    from .five_product_audit import audit

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path)
    parser.add_argument("--nick", action="store_true")
    args = parser.parse_args()
    path = Path("normal_parts_nick.xz" if args.nick else "normal_parts_flank.xz")
    records = {} if args.folder is not None else read(path)
    for seed in ("42", "7"):
        rows = previous(seed)
        if args.folder is not None:
            records[seed] = {n: read(args.folder / f"{n}{seed}.xz") for n in rows}
        for name, result in records[seed].items():
            print(seed, name, "candidate coverage", coverage(rows[name], result))
        print(seed, "structural bound", structural_bound(rows, records[seed]))
        for mode in ("mass", "confidence", "both"):
            out = replay(rows, records[seed], mode)
            print(
                seed,
                mode,
                [
                    (n, k, v)
                    for n, d in out.items()
                    for k, v in d.items()
                    if v != rows[n][k]
                ],
            )
            for n, g, result in audit(out):
                if n == "all" or not result[-1]:
                    print(n, g, result)
    if args.folder is not None:
        with lzma.open(path, "wt") as f:
            json.dump(records, f, allow_nan=False)
