"""Audit round-part corrections alongside independently averaged material scores."""

import numpy as np

from .extent_mass_results import read, report
from .logical_scan_results import summarize
from .material_repeat import PARTNERS
from .partial_parts import complete


def paired(first, second):
    if first["details"].keys() != second["test"].keys() or len(
        first["validation"]
    ) != len(second["validation"]):
        raise ValueError("Material measurements must cover the same images")
    valid = np.mean([first["validation"], second["validation"]], axis=0)
    values = {k: (r[0] + second["test"][k]) / 2 for k, r in first["details"].items()}
    return valid, values


def apply(
    prior, region, absent, round_alarm, row, expected, limit, severity, gate, disk
):
    if absent:
        return region
    if not round_alarm or not complete(row, expected, limit):
        return prior
    if severity > gate:
        return disk
    return [prior[0], 0, 0]


def audit():
    models = read("partial_parts")
    arcs = read("partial_arc")
    materials = read("extent_mass")
    repeats = read("material_repeat")
    dense = read("extent_dense")
    rounds = read("peak_set_full")
    for n, s, methods in report():
        first = materials[n][s]
        valid, amount = paired(first, repeats[PARTNERS[s]])
        weak = min(v[0][1] for v in dense[n][s]["validation"])
        for hide in ("False", "True"):
            model = models[s + hide]
            damage = arcs[s + hide]
            limit = max(row[-1][0] for row in model["validation"])
            gate = max(damage["validation"])
            for mode, threshold in [
                ("single", min(first["validation"])),
                ("average", min(valid)),
                (
                    "robust",
                    np.median(valid) - 3 * np.median(abs(valid - np.median(valid))),
                ),
            ]:
                rows = {}
                for key, prior in methods["box_base"].items():
                    value, region = first["details"][key]
                    if mode != "single":
                        value = amount[key]
                    absent = (
                        dense[n][s]["details"][key][0][1] < weak and value < threshold
                    )
                    alarm = rounds[n][1][key][1]["bounds" + s][2] > 0
                    severity, _, (disk, _) = damage["test"][key]
                    row = np.asarray(model["test"][key])
                    rows[key] = apply(
                        prior,
                        region,
                        absent,
                        alarm,
                        row,
                        model["expected"],
                        limit,
                        severity,
                        gate,
                        disk,
                    )
                yield s, hide, mode, rows


if __name__ == "__main__":
    for s, hide, mode, rows in audit():
        summary = summarize(rows)
        print(
            s,
            hide,
            mode,
            *[
                round(summary[g]["dice"], 3)
                for g in ("logical_anomalies", "structural_anomalies", "combined")
            ],
            summary["logical_anomalies"]["misses"],
            summary["clean"],
            sum(k.startswith("structural") and v[2] > 100000 for k, v in rows.items()),
        )
