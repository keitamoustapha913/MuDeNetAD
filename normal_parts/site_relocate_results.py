"""Measure corrected full-frame masks and harm to local outlines."""

import numpy as np

from .extent_mass_results import read
from .five_product_audit import audit
from .site_match_results import baseline, report
from .site_relocate import ensemble_keys
from .site_scene_results import apply


def check_control(data, prior):
    if data.keys() != prior.keys():
        raise ValueError("Missing products")
    for name, r in data.items():
        old = prior[name]
        if any(r[k] != old[k] for k in ("n", "keys", "area")):
            raise ValueError("Different photographs")
        for method, scores in old["scores"].items():
            seed = method.removeprefix("transfer")
            key = (
                ("transfer" if method.startswith("transfer") else "")
                + "original"
                + seed
            )
            current = r["scores"][key]
            np.testing.assert_allclose(current, scores, atol=1e-5)


def changes(old, rows, data):
    correct = wrong = 0
    for name, records in rows.items():
        for key, (t, h, p) in records.items():
            if old[name][key] == [t, h, p]:
                continue
            if p != data[name]["area"] or h != t or not old[name][key][2]:
                raise ValueError("Unexpected change")
            if t == p:
                correct += 1
            else:
                wrong += 1
    return correct, wrong


if __name__ == "__main__":
    data = read("site_relocate")
    check_control(data, read("site_scene"))
    for seed in ("42", "7"):
        old = baseline(seed)
        for prefix in ("", "transfer"):
            for record in data.values():
                scores = record["scores"]
                scores[prefix + "ensemble"] = np.mean(
                    [scores[prefix + k] for k in ensemble_keys()], axis=0
                )
            for method in [
                prefix + m + seed for m in ("original", "parts", "mixed")
            ] + [prefix + "ensemble"]:
                rows = apply(old, data, method, resize_only=True)
                total, _ = report(rows)
                logical = [
                    round(v[0], 2)
                    for n, g, v in audit(rows)
                    if g == "logical_anomalies" and n != "all"
                ]
                print(
                    method,
                    changes(old, rows, data),
                    logical,
                    total["logical_anomalies"],
                    total["structural_anomalies"][0],
                    total["combined"][0],
                )
