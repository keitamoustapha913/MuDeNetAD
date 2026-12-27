"""Report stationary-site discovery and matched neural controls."""

from .extent_mass_results import read
from .logical_scan_results import summarize

if __name__ == "__main__":
    for name, (info, _) in read("site_set").items():
        print(name, info.get("count"), info.get("separation"), info.get("stable"))
    for source in ("site_mass", "site_chroma"):
        for name, (validation, rows) in read(source).items():
            for method, valid in validation.items():
                m = summarize({k: r[method] for k, r in rows.items()})
                print(
                    name,
                    source,
                    method,
                    valid,
                    m["logical_anomalies"],
                    m["clean"],
                    m["structural_anomalies"]["dice"],
                    m["combined"]["dice"],
                )
