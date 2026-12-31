"""Audit masked surface neighborhoods with both earlier surface checks removed."""

import argparse
import json
import math
from pathlib import Path

from .change_regions_results import unpack
from .change_support import WINDOWS, prefer_wide
from .material_regions_results import summarize_rows
from .multi_vacancy_results import annotations
from .native_surface_results import compare as detail
from .path_palette_results import palette_rows
from .surface_slit_results import compare as slit

METHODS = tuple(f"window_{i}" for i in WINDOWS) + ("combined_scales",)


def compare(prior, rectangle, record, seed):
    rows = {
        k: (t, [rectangle[k][1][-1]] + [m[1]] * len(WINDOWS) + [rectangle[k][1][-1]])
        for k, (t, m) in prior.items()
    }
    if record is None:
        return rows
    run = record[str(seed)]
    limits = run["limits"]

    def valid(matrix):
        return len(matrix) == 2 and all(
            len(r) == len(WINDOWS) and all(map(math.isfinite, r)) for r in matrix
        )

    if not valid(limits) or not run["images"].keys() <= prior.keys():
        raise ValueError("Invalid validation limits or image set")
    for key, (total, peaks, options) in run["images"].items():
        t, masks = rows[key]
        if (
            total != t
            or not valid(peaks)
            or len(options) != len(WINDOWS)
            or not any(options)
        ):
            raise ValueError("Invalid response evidence")
        for idx, pair in enumerate(options):
            if pair is None:
                continue
            h, a = pair
            if (
                not all(peaks[r][idx] > limits[r][idx] for r in range(2))
                or type(h) is not int
                or type(a) is not int
                or not 0 <= h <= min(t, a)
                or not 0 < a <= 640**2
            ):
                raise ValueError("Insufficient evidence for detail")
            if not masks[idx + 1][1]:
                masks[idx + 1] = pair
        if not prior[key][1][1][1]:
            if options[1] is not None and prefer_wide(peaks, limits):
                masks[-1] = options[1]
            elif not masks[0][1] and options[0] is not None:
                masks[-1] = options[0]
    return rows


def support_rows(truth, seed):
    def archive(s):
        data = json.loads(Path("normal_parts_" + s + "_results.json").read_text())
        if data.keys() != truth.keys():
            raise ValueError("Product set changed")
        return data

    a, b, c = map(archive, ["change_slit", "change_native", "change_support"])
    for p, base in palette_rows(truth, seed, archive("path_palette")):
        _, n = unpack(a[p], b[p])
        if (n is None) != (c[p] is None):
            raise ValueError("Region eligibility changed")
        prior = slit(base, None, seed)
        yield p, compare(prior, detail(prior, n, seed), c[p], seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    truth = annotations(parser.parse_args().roots)
    for seed in (42, 7):
        result = summarize_rows(support_rows(truth, seed), METHODS)
        for product, groups in result.items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
