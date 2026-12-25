"""Measure changes after protecting independent compact inventory alarms."""

import argparse
import json
from pathlib import Path

from .logical_scan_results import summarize
from .orphan_body_results import compare as proposals
from .surface_envelope_results import compare as surface


def compare(prior, trigger, signals, first, second, guard):
    if guard.keys() != second["images"].keys():
        raise ValueError("Missing compact decisions")
    old = proposals(prior, first, trigger, signals)
    new = proposals(prior, second, trigger, signals)
    result = {"before": prior}
    for name in ("mid", "surface", "confirmed", "suppress"):
        for method, rows in [("original", old), ("separated", new)]:
            selected = rows[name].copy()
            for k, area in guard.items():
                if type(area) is not int or area < 0 or (area and area != prior[k][2]):
                    raise ValueError("Inconsistent compact mask")
                if area:
                    selected[k] = prior[k]
            result[method + "_" + name] = selected
    return result


def run(root, archive):
    def load(name):
        return json.loads((root / f"normal_parts_{name}_results.json").read_text())

    base = load("shared_composition")
    envelope = load("surface_envelope")
    triggers = load("hidden_anchor")
    old = load("orphan_body")
    data = (
        {
            s: {
                k: json.loads((archive / f"{s}-{k}.json").read_text())
                for k in ("guard", "body")
            }
            for s in base
        }
        if archive.is_dir()
        else json.loads(archive.read_text())
    )
    if base.keys() != data.keys():
        raise ValueError("Missing seed")
    out = {}
    for s, products in base.items():
        (mobile,) = [p for p, v in products.items() if v["route"] == "mobile"]
        prior = {
            p: surface(r["images"], envelope[s][p])["global_fallback"]
            for p, r in products.items()
        }
        result = compare(
            prior[mobile],
            triggers[s],
            envelope[s][mobile]["images"],
            old[s],
            data[s]["body"],
            data[s]["guard"],
        )
        out[s] = {}
        for mode, rows in result.items():
            total = {
                k.replace("/", f"/{p}/", 1): v
                for p, values in (prior | {mobile: rows}).items()
                for k, v in values.items()
            }
            out[s][mode] = {
                "mobile": summarize(rows),
                "overall": summarize(total),
                "changed": [k for k, v in rows.items() if v != prior[mobile][k]],
            }
    return data if archive.is_dir() else out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_separate_body_results.json"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
