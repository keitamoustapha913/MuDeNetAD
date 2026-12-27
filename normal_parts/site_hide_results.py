"""Measure disjoint view agreement calibrated on healthy validation images."""

from .extent_mass_results import read
from .site_fine_results import details, summarize
from .site_hide import confident
from .site_match_results import decisions
from .site_variant_results import current


def apply(old, data, method, index=2, threshold=0.2, replace=True):
    if old.keys() != data.keys():
        raise ValueError("Different collections")
    result = {}
    for name, r in data.items():
        result[name] = old[name].copy()
        if "scores" not in r:
            continue
        flags = decisions(r, method, index)
        if not old[name].keys() == flags.keys() == r["images"].keys():
            raise ValueError("Different photographs")
        for key, (t, h, p) in old[name].items():
            if flags[key] and (replace or p == 0):
                result[name][key] = [t, *r["images"][key][str(threshold)]]
    return result


def consensus(old, data, threshold=0.2):
    if old.keys() != data.keys():
        raise ValueError("Different collections")
    result = {}
    for name, r in data.items():
        updated = old[name].copy()
        if "scores" in r:
            flags = confident(r["scores"]["visible42"], r["n"]) & confident(
                r["scores"]["visible7"], r["n"]
            )
            if (
                len(set(r["keys"])) != len(r["keys"])
                or set(r["keys"]) != updated.keys()
                or r["images"].keys() != updated.keys()
            ):
                raise ValueError("Different photographs")
            for key, flag in zip(r["keys"], flags, strict=True):
                t, _, p = updated[key]
                if not p and flag:
                    updated[key] = [t, *r["images"][key][str(threshold)]]
        result[name] = updated
    return result


if __name__ == "__main__":
    data = read("site_hide")
    for seed in ("42", "7"):
        old, _ = current(seed)
        print(seed, "prior", *summarize(old))
        for method in ("visible" + seed, seed):
            for name, r in data.items():
                if "scores" in r:
                    flags = decisions(r, method, 2)
                    print(
                        name,
                        method,
                        [
                            (
                                g,
                                sum(
                                    int(v) for k, v in flags.items() if k.startswith(g)
                                ),
                            )
                            for g in ("good", "logical", "structural")
                        ],
                    )
            for i in (0, 1, 2):
                for t in (0.1, 0.2, 0.3):
                    rows = apply(old, data, method, i, t)
                    print(method, i, t, *summarize(rows))
                    if i == 2 and t == 0.2:
                        details(rows)

        for t in (0.1, 0.2, 0.3):
            rows = consensus(old, data, t)
            print(seed, "confirmed", t, *summarize(rows))
            if t == 0.2:
                details(rows)
