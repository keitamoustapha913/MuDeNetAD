"""Verify the overlap of learned background and silhouette warnings."""

from .region_repair_results import inspect


def compare(prior, stage):
    inspect(prior, stage)
    variants = {name: prior.copy() for name in ("any", "majority", "strict")}
    for k, (truth, maps) in stage["images"].items():
        if "patch" not in maps:
            if maps.keys() - {"gap"}:
                raise ValueError("Unexpected overlap without background")
            continue
        common = maps.get("common", [0, 0])
        union = maps["union"]
        for pair in (maps["patch"], maps.get("gap", [0, 0])):
            if not 0 <= pair[0] - common[0] <= pair[1] - common[1]:
                raise ValueError("Impossible shared pixels")
        for i in range(2):
            if common[i] + union[i] != maps["patch"][i] + maps.get("gap", [0, 0])[i]:
                raise ValueError("Incorrect pixel union")
        for name, f in (("any", 0), ("majority", 0.5), ("strict", 0.75)):
            if common[1] > f * union[1]:
                variants[name][k] = [truth, *union]
    return variants


def run(root, *, return_rows=False):
    from .logical_scan_results import summarize
    from .patch_balance_results import read
    from .proposal_diffusion_results import run as previous

    rows = previous(root, return_rows=True)
    records = read(root / "normal_parts_spatial_intrusion_results.json.xz")
    neural = read(root / "normal_parts_background_intrusion_results.json.xz")
    silhouette = read(root / "normal_parts_masked_outline_results.json.xz")
    if records.keys() != rows.keys():
        raise ValueError("Missing spatial fit")
    reports = {}
    for s, prior in rows.items():
        record = records[s]
        for k, (truth, maps) in record["images"].items():
            for source, before, after in (
                (neural[s]["radius"], "1_9", "patch"),
                (silhouette[s]["screw_bag"], "stat_grow9", "gap"),
            ):
                t, m = source["images"][k]
                if truth != t or maps.get(after) != m.get(before):
                    raise ValueError("Different proposal")
        variants = compare(prior, record)
        reports[s] = (
            variants["majority"]
            if return_rows
            else {name: summarize(r) for name, r in variants.items()}
        )
    return reports


if __name__ == "__main__":
    import json
    from pathlib import Path

    print(json.dumps(run(Path(".")), allow_nan=False))
