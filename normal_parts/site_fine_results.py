"""Audit fine local outlines with frozen scene and inventory decisions."""

import numpy as np

from .extent_mass_results import read
from .five_product_audit import audit
from .site_match_results import baseline, decisions, report
from .site_relocate import ensemble_keys
from .site_scene_results import apply


def current(seed):
    scene = read("site_relocate")
    for record in scene.values():
        scores = record["scores"]
        scores["ensemble"] = np.mean([scores[k] for k in ensemble_keys()], axis=0)
    return apply(baseline(seed), scene, "ensemble", resize_only=True), {
        name: r["area"] for name, r in scene.items()
    }


def refine(old, area, discovery, data, outline, alarm=None, *, replace=True):
    if not old.keys() == area.keys() == discovery.keys() == data.keys():
        raise ValueError("Different collections")
    result = {}
    for name, rows in old.items():
        updated = rows.copy()
        if not replace or discovery[name][0]["separation"] <= 1:
            record = data[name]
            proposals = record["images"]
            flags = decisions(record, *alarm) if alarm else dict.fromkeys(rows, False)
            if proposals.keys() != rows.keys() or flags.keys() != rows.keys():
                raise ValueError("Different photos")
            for key, (t, _, p) in rows.items():
                if (replace and 0 < p < area[name]) or (not p and flags[key]):
                    updated[key] = [t, *proposals[key][outline]]
        result[name] = updated
    return result


def consensus(old, proposed, scale):
    if old.keys() != proposed.keys() or old.keys() != scale.keys():
        raise ValueError("Different collections")
    result = {}
    for name, r in old.items():
        flags = decisions(scale[name], "postlocal", 1)
        if flags.keys() != r.keys() or proposed[name].keys() != r.keys():
            raise ValueError("Different photos")
        result[name] = {k: proposed[name][k] if flags[k] else v for k, v in r.items()}
    return result


def summarize(rows):
    total, _ = report(rows)
    return [
        *total["logical_anomalies"],
        *total["structural_anomalies"][:3],
        total["combined"][0],
    ]


def small(rows, area):
    subset = [
        (t, h, p)
        for name, records in rows.items()
        for key, (t, h, p) in records.items()
        if key.startswith("structural_anomalies/") and 0 < t * 256 < area[name]
    ]
    return (
        len(subset),
        sum(h == 0 for _, h, _ in subset),
        round(float(np.mean([200 * h / (t + p) for t, h, p in subset])), 2),
    )


def details(rows):
    for name, g, (score, m, miss, alarm, _) in audit(rows):
        if name != "all" and g != "combined":
            print(name, g, round(score, 2), round(m, 2), miss, alarm)


if __name__ == "__main__":
    data = read("site_fine")
    discovery = read("site_set")
    for seed in ("42", "7"):
        old, area = current(seed)
        args = old, area, discovery, data
        print(seed, "base", *summarize(old), small(old, area))
        details(old)
        for method in ("region", "mild"):
            for prefix in ("", "low", "high"):
                tag = prefix + method + seed
                rows = refine(*args, tag)
                print(tag, "fixed", *summarize(rows))
                if tag == "region" + seed:
                    details(rows)
            for i in range(3):
                tag = method + seed
                rows = refine(*args, tag, (tag, i), replace=False)
                print(tag, "add", i, *summarize(rows), small(rows, area))

        tag = "region" + seed
        added = refine(*args, tag, (tag, 0), replace=False)
        agreed = consensus(old, added, read("site_scale"))
        print(seed, "agreed", *summarize(agreed), small(agreed, area))
        details(agreed)
