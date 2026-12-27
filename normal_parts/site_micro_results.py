"""Count newly localized defects and additional false alarms."""

from .extent_mass_results import read
from .site_fine_results import consensus, details, refine, small, summarize
from .site_fine_results import current as original
from .site_match_results import decisions


def current(seed):
    old, area = original(seed)
    tag = "region" + seed
    fine = refine(
        old, area, read("site_set"), read("site_fine"), tag, (tag, 0), replace=False
    )
    return consensus(old, fine, read("site_scale")), area


def agreed(old, data, seed, outline):
    if old.keys() != data.keys():
        raise ValueError("Different collections")
    result = {}
    for name, r in data.items():
        local = decisions(r, seed, 1)
        palette = decisions(r, "global", 1)
        if not old[name].keys() == local.keys() == r["images"].keys():
            raise ValueError("Different photographs")
        result[name] = {
            k: [v[0], *r["images"][k][outline]]
            if not v[2] and local[k] and palette[k]
            else v
            for k, v in old[name].items()
        }
    return result


def compare(seed, data):
    old, area = current(seed)
    discovery = read("site_set")
    print(seed, "prior", *summarize(old), small(old, area))
    for mode in ("global", "local", seed):
        for index in (0, 1, 2):
            for prefix in ("", "low"):
                rows = refine(
                    old,
                    area,
                    discovery,
                    data,
                    prefix + mode,
                    (mode, index),
                    replace=False,
                )
                print(seed, prefix + mode, index, *summarize(rows), small(rows, area))
                if mode == seed and index == 1 and not prefix:
                    details(rows)

    for mode in ("global", seed):
        rows = agreed(old, data, seed, "low" + mode)
        print(seed, "agreed", mode, *summarize(rows), small(rows, area))
        if mode == seed:
            details(rows)


if __name__ == "__main__":
    data = read("site_micro")
    for seed in ("42", "7"):
        compare(seed, data)
