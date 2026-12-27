"""Verify repeated discovery and identical controls across two fits."""

from pathlib import Path

from .object_quantity_results import baseline, compare, read


def audit(old, new):
    if old.keys() != new.keys():
        raise ValueError("Different collection coverage")
    for name, r in old.items():
        current = new[name]
        if r is None or current is None:
            if current is not r:
                raise ValueError("Search changed")
            continue
        if r["images"].keys() != current["images"].keys():
            raise ValueError("Missing predictions")
        for k, v in r["report"].items():
            if current["report"][k] != v:
                raise ValueError("Calibration changed")
        for key, (t, opts) in current["images"].items():
            prior = {
                k: v for k, v in opts.items() if not k.startswith(("average", "layout"))
            }
            if [t, prior] != r["images"][key]:
                raise ValueError("Control changed")
            for mode in ("average", "layout"):
                if mode + "_confident" in opts and opts[
                    mode + "_confident"
                ] != opts.get(mode):
                    raise ValueError("Inconsistent confident mask")


if __name__ == "__main__":
    old = read(Path("normal_parts_object_quantity.xz"))
    data = read(Path("normal_parts_object_partition.xz"))
    if old.keys() != data.keys():
        raise ValueError("Missing seeds")
    for seed, records in data.items():
        audit(old[seed], records)
        print(seed)
        compare(baseline(seed), records)
