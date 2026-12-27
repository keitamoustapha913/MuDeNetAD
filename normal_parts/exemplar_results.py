"""Audit nearest-normal evidence on regenerated whole-image proposals."""

import json
import lzma
import sys
from pathlib import Path

import numpy as np

from .canopy_results import ARCHIVE as ORIGINAL
from .canopy_results import MODES, before, read
from .exemplar import calibrate, joint, select
from .five_product_audit import COUNTS, audit
from .flank_results import validate

ARCHIVE = Path("normal_parts_exemplar.xz")


def compact(record):
    # Only the fresh hit and area counts are needed when masks change.
    for r in record.values():
        for key, opts in r.get("recount", {}).items():
            r["recount"][key] = [v[1:] for v in opts]
    return record


def verify(rows, prior, data):
    if rows.keys() != data.keys() or rows.keys() != prior.keys():
        raise ValueError("Different products")
    checked = {}
    for n, r in data.items():
        ref = prior[n]
        if (
            rows[n].keys() != r["images"].keys()
            or ref["images"].keys() != rows[n].keys()
        ):
            raise ValueError("Different images")
        updates = r.get("recount", {})
        if updates.keys() - rows[n].keys():
            raise ValueError("Unexpected recount")
        if len(r["cal"]) != len(ref["cal"]):
            raise ValueError("Missing validation photos")
        calibrate(r["cal"])
        for group in [*r["cal"], *r["images"].values()]:
            if len(group) > 5:
                raise ValueError("Too many proposals")
            for x in group:
                if (
                    len(x) != 5
                    or not np.isfinite(x).all()
                    or min(x) < 0
                    or x[4] > 1
                    or x[0] > x[2]
                    or x[1] > x[3]
                ):
                    raise ValueError("Invalid comparison")
        checked[n] = {}
        for k, values in r["images"].items():
            truth, original = ref["images"][k]
            validate(rows[n][k], truth)
            counts = updates.get(k, [item[1:] for item in original])
            if len(counts) != len(values):
                raise ValueError("Different proposals")
            checked[n][k] = []
            for h, p in counts:
                validate([truth, h, p], truth)
                checked[n][k].append([truth, h, p])
    return checked


def replay(rows, prior, data, **params):
    prior = verify(rows, prior, data)
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in data.items():
        cut = calibrate(r["cal"])
        for k, values in r["images"].items():
            if rows[n][k][2]:
                continue
            j = select(values, cut, **params)
            if j is not None:
                out[n][k] = prior[n][k][j]
    return out


def report(rows, prior, data):
    for feature in range(4):
        for margin, overlap in [(1.0, 0.0), (1.0, 0.25), (1.2, 0.25)]:
            out = replay(
                rows, prior, data, feature=feature, margin=margin, overlap=overlap
            )
            changes = [
                (n[:3], k[-3:], round(200 * h / (t + p), 1))
                for n, d in out.items()
                for k, (t, h, p) in d.items()
                if not rows[n][k][2] and p and t
            ]
            result = next(
                v
                for n, g, v in audit(out)
                if n == "all" and g == "structural_anomalies"
            )
            print(feature, margin, overlap, result, changes, flush=True)


def joint_replay(rows, reference, record, **params):
    checked = {
        m: verify(rows, reference[m], {n: v[m] for n, v in record.items()})
        for m in MODES
    }
    out = {n: d.copy() for n, d in rows.items()}
    for n, r in record.items():
        cuts = [calibrate(r[m]["cal"]) for m in MODES]
        for k, old in rows[n].items():
            if old[2]:
                continue
            groups = [r[m]["images"][k] for m in MODES]
            choice = joint(groups, cuts, **params)
            if choice is None:
                continue
            i, j = choice
            out[n][k] = checked[MODES[i]][n][k][j]
    return out


def compare(rows, reference, record):
    for features in ((1, 3), (0, 2), (1,), (3,)):
        for margin, overlap in (
            (1.2, 0.5),
            (1.4, 0.25),
            (1.4, 0.5),
            (1.4, 0.6),
            (1.5, 0.5),
        ):
            out = joint_replay(
                rows,
                reference,
                record,
                features=features,
                margin=margin,
                overlap=overlap,
            )
            changed = [
                (n[:3], k, v)
                for n, d in out.items()
                for k, v in d.items()
                if v != rows[n][k]
            ]
            result = next(
                v
                for n, g, v in audit(out)
                if n == "all" and g == "structural_anomalies"
            )
            print("joint", features, margin, overlap, result, changed, flush=True)


def current(seed):
    return joint_replay(before(seed), read(ORIGINAL)[seed], read(ARCHIVE)[seed])


if __name__ == "__main__":
    old = read(ORIGINAL)
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
        archive = {
            s: {n: compact(read(folder / f"{n}{s}_dist.xz")) for n in COUNTS}
            for s in ("42", "7")
        }
    else:
        archive = read(ARCHIVE)
    for seed, record in archive.items():
        rows = before(seed)
        compare(rows, old[seed], record)
        for mode in MODES:
            print(seed, mode, flush=True)
            report(rows, old[seed][mode], {n: v[mode] for n, v in record.items()})
    if len(sys.argv) > 1:
        with lzma.open(ARCHIVE, "wt") as f:
            json.dump(archive, f, allow_nan=False)
