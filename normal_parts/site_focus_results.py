"""Audit whether learned local identity changes predictions."""

from .extent_mass_results import read
from .five_product_audit import audit
from .site_fine_results import summarize
from .site_focus import flags
from .site_gap_results import apply as gap
from .site_gap_results import current as prior


def current(seed):
    rows, areas = prior(seed)
    return gap(rows, read("site_gap"), seed), areas


def apply(old, data, base, strict=False, replace=True, support=()):
    if old.keys() != data.keys() or data.keys() != base.keys():
        raise ValueError("Different products")
    out = {}
    for name, r in data.items():
        updated = old[name].copy()
        if r:
            if set(r["keys"]) != updated.keys() or r["keys"] != base[name]["keys"]:
                raise ValueError("Different photos")
            alarms = flags(r["scores"]["42"], r["n"], strict, support) & flags(
                r["scores"]["7"], r["n"], strict, support
            )
            for k, alarm in zip(r["keys"], alarms, strict=True):
                t, _h, p = updated[k]
                if alarm and (replace or not p):
                    updated[k] = [t, *base[name]["images"][k]["0.2"]]
        out[name] = updated
    return out


if __name__ == "__main__":
    base = read("site_hide")
    for s in ("42", "7"):
        old, _ = current(s)
        print(s, "prior", summarize(old))
        for mode in ("site_focus", "site_focus_cv", "site_focus_sliding"):
            data = read(mode)
            for strict in (False, True):
                for replace in (False, True):
                    rows = apply(old, data, base, strict, replace)
                    print(s, mode, strict, replace, summarize(rows))
                    if replace:
                        for n, g, (score, m, miss, alarm, _) in audit(rows):
                            if data.get(n):
                                print(
                                    n, g[:1], round(score, 2), round(m, 2), miss, alarm
                                )
        for support in ((3,), (4,), (5,), (3, 5)):
            rows = apply(old, read("site_focus_sliding"), base, False, True, support)
            print(s, "support", support, summarize(rows))
            for n, g, (score, m, miss, alarm, _) in audit(rows):
                if data.get(n):
                    print(n, g[:1], round(score, 2), round(m, 2), miss, alarm)
