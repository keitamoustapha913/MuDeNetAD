"""Check whether surface evidence can safely fill a previously empty outline."""

import numpy as np

from .extent_mass_results import read
from .five_product_audit import audit
from .occlusion_results import current as before
from .rare_patch_results import records


def apply(prior, proposals, confirmation, seed, *, gate="margin", all_methods=False):
    result = {}
    for name, rows in prior.items():
        evidence = confirmation[name]
        normal = evidence["validation"] + evidence["held"]
        limits = {
            "margin": max(normal) + float(np.std(normal)),
            "both": max(evidence["validation"] + evidence["held"]),
            "validation": max(evidence["validation"]),
            "none": -1,
        }
        source = proposals[name]["rows"]
        required = (
            list(source) if all_methods else ["meanmax", seed + "max", seed + "joint"]
        )
        if evidence["test"].keys() != rows.keys():
            raise ValueError("Different photo sets")
        updated = rows.copy()
        for key, row in rows.items():
            proposal = source[seed + "joint"][key]
            if proposal[0] != row[0]:
                raise ValueError("Different annotation areas")
            if (
                not row[2]
                and evidence["test"][key] > limits[gate]
                and all(source[m][key][2] > 0 for m in required)
            ):
                updated[key] = proposal
        result[name] = updated
    return result


def current(seed):
    return apply(before(seed), records(), read("rare_confirm"), seed)


if __name__ == "__main__":
    data = records()
    evidence = read("rare_confirm")
    for s in ("42", "7"):
        previous = before(s)
        for all_methods in (False, True):
            for gate in ("none", "validation", "both", "margin"):
                r = apply(
                    previous, data, evidence, s, gate=gate, all_methods=all_methods
                )
                print(
                    s,
                    all_methods,
                    gate,
                    [
                        (n, k, v, round(evidence[n]["test"][k], 2))
                        for n, rows in r.items()
                        for k, v in rows.items()
                        if previous[n][k] != v
                    ],
                )
                print(
                    next(
                        z
                        for n, g, z in audit(r)
                        if n == "all" and g == "structural_anomalies"
                    )
                )
