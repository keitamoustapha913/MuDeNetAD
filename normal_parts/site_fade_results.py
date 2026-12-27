"""Recount path proposals with the same priority as PathReview."""

import sys
from pathlib import Path

import cv2 as cv

from .patch_balance_results import read as load_record
from .site_audit import check
from .site_recover_results import validate
from .site_thread_results import audit, read
from .site_thread_results import runs as prior


def apply(rows, original, loose, fade, mode="combined"):
    order = {
        "original": ("original",),
        "detached": ("detached", "original"),
        "fade": ("fade",),
        "combined": ("detached", "fade", "original"),
    }[mode]
    if any(d.keys() != rows.keys() for d in (original, loose, fade)):
        raise ValueError("Different path photos")
    out = rows.copy()
    for k, (truth, _, size) in rows.items():
        options = {}
        for name, records, kind in [
            ("original", original, "local"),
            ("detached", loose, "matched"),
            ("fade", fade, "local"),
        ]:
            area, proposals = records[k]
            validate([area, *proposals.get(kind, [0, 0])], truth)
            if kind in proposals:
                options[name] = [truth, *proposals[kind]]
        if not size:
            out[k] = next((options[name] for name in order if name in options), rows[k])
    return out


def runs(verbose=False):
    data = read("site_fade")
    baseline = load_record(Path("normal_parts_strand_results.json.xz"))
    loose = load_record(Path("normal_parts_loose_strand.json.xz"))["images"]
    results = {}
    for s, (d, a) in prior().items():
        selected = {n for n, rec in data[s].items() if rec is not None}
        if data[s].keys() != d.keys() or selected != baseline[s].keys():
            raise ValueError("Different path collections")
        for mode in ("original", "detached", "fade", "combined"):
            new = d.copy()
            for n in selected:
                new[n] = apply(d[n], baseline[s][n]["images"], loose, data[s][n], mode)
            if mode == "combined":
                results[s] = (new, a)
            if verbose:
                for name, g, row in audit(new):
                    if (name in selected or name == "all") and (
                        g == "structural_anomalies" or mode == "combined"
                    ):
                        print(s, mode, name, g, row, flush=True)
                if mode == "combined":
                    print(
                        [
                            (n, k, v)
                            for n in selected
                            for k, v in new[n].items()
                            if v != d[n][k]
                        ]
                    )
    return results


if __name__ == "__main__":
    cv.setNumThreads(1)
    results = runs(True)
    if len(sys.argv) > 1:
        check(results, [Path(p) for p in sys.argv[1:]])
