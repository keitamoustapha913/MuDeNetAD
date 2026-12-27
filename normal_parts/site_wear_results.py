"""Report every pooled target and the per-photo performance after surface checks."""

from .mobile_wear_results import replay
from .site_seam_results import audit, read
from .site_seam_results import runs as prior
from .site_unexplained_results import mobile


def runs(verbose=False):
    data = read("mobile_wear")
    eligible = mobile()
    out = {}
    for s, (d, a) in prior().items():
        if data[s].keys() != eligible:
            raise ValueError("Different mobile collections")
        new = replay(d, data[s])
        out[s] = (new, a)
        if verbose:
            for mode in (
                "before",
                "surface",
                "extension",
                "raw",
                "tight",
                "half",
                "full",
            ):
                r = replay(d, data[s], mode)
                for name, g, (score, m, x, b, ok) in audit(r):
                    if name in eligible and g == "structural_anomalies":
                        print(s, mode, name, round(score, 4), round(m, 4), x, b)
            for n in eligible:
                print(
                    s,
                    "changed",
                    [(k, d[n][k], v) for k, v in new[n].items() if v != d[n][k]],
                )
    return out


if __name__ == "__main__":
    for s, (d, _) in runs(True).items():
        print(s, sum(ok and n != "all" for n, g, (*_, ok) in audit(d)), "of 15")
        for n, g, (score, m, x, b, ok) in audit(d):
            print(s, n, g, round(score, 4), round(m, 4), x, b, ok)
