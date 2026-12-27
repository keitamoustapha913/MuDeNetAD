"""Measure whether local variant disagreement recovers logical defects."""

from .extent_mass_results import read
from .site_fine_results import summarize
from .site_match_results import decisions
from .site_micro_results import agreed
from .site_micro_results import current as original


def current(seed):
    old, area = original(seed)
    return agreed(old, read("site_micro"), seed, "low" + seed), area


def apply(old, data, seed, index, outline, minimum=0.5, replace=False):
    if old.keys() != data.keys():
        raise ValueError("Different collections")
    result = {}
    for name, r in data.items():
        if r["quality"] <= minimum:
            result[name] = old[name].copy()
            continue
        flags = decisions(r, seed, index)
        if not old[name].keys() == flags.keys() == r["images"].keys():
            raise ValueError("Different photographs")
        result[name] = {
            k: [v[0], *r["images"][k][outline + seed]]
            if flags[k] and (replace or not v[2])
            else v
            for k, v in old[name].items()
        }
    return result


def compare(data, minimum):
    print("minimum", minimum)
    for seed in ("42", "7"):
        old, _ = current(seed)
        print(seed, "prior", *summarize(old))
        for index in range(3):
            for name, r in data.items():
                if r["quality"] <= minimum:
                    continue
                flags = decisions(r, seed, index)
                print(
                    seed,
                    index,
                    name,
                    round(r["quality"], 3),
                    *[
                        sum(v for k, v in flags.items() if k.startswith(g))
                        for g in ("good", "logical", "structural")
                    ],
                )
            for base in ("appearance", "weighted", "position"):
                for prefix in ("", "low"):
                    for replace in (False, True):
                        outline = prefix + base
                        rows = apply(
                            old,
                            data,
                            seed,
                            index,
                            outline,
                            minimum=minimum,
                            replace=replace,
                        )
                        print(seed, index, outline, replace, *summarize(rows))


if __name__ == "__main__":
    import sys

    data = read(sys.argv[1] if len(sys.argv) > 1 else "site_variant")
    compare(data, 0.2)
