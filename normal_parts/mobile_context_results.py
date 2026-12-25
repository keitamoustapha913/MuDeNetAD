"""Cross-check every intermediate prediction against the independent scans."""

import argparse
import json
from pathlib import Path

from .endpoint_context_results import previous
from .logical_scan_results import summarize
from .motif_surplus_results import narrow, references
from .motif_surplus_results import verify as verify_motifs


def audit(run, expected):
    rows = run["images"]
    if not rows or any(rows.keys() != stage.keys() for stage in expected.values()):
        raise ValueError("Different image set")
    for key, masks in rows.items():
        if masks != {name: stage[key] for name, stage in expected.items()}:
            raise ValueError(f"Different prediction counts at {key}")
    return {
        name: summarize({key: m[name] for key, m in rows.items()}) for name in expected
    }


def verify(runs, root):
    def load(name):
        return json.loads((root / f"normal_parts_{name}_results.json").read_text())

    base = load("mobile_completion")
    paired = previous(root)
    ends = references(root)
    motifs = load("motif_surplus")
    verify_motifs(motifs, root)
    if runs.keys() != base.keys():
        raise ValueError("Different products")
    reports = {}
    for product, pairs in runs.items():
        if pairs.keys() != base[product].keys():
            raise ValueError("Different seeds")
        reports[product] = {}
        for seed, run in pairs.items():
            endpoint, logical = ends[product][seed]
            expected = {
                "prior": {
                    k: v["full"] for k, v in base[product][seed]["images"].items()
                },
                "logical": logical,
                "paired": paired[product][seed],
                "ends": endpoint,
                "full": narrow(motifs[product][seed]["images"], endpoint, logical),
            }
            reports[product][seed] = audit(run, expected)
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.archive.read_text()), args.root), indent=2))
