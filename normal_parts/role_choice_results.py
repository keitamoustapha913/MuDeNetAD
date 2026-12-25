"""Verify held-product controls and summarize real masks and normal deletions."""

import argparse
import json
from pathlib import Path

from .shared_completion_results import measure
from .soft_layout_results import audit

METHODS = ("held", "strongest", "raw", "bounded", "adjusted")


def run(root, directory=None):
    old = json.loads((root / "normal_parts_soft_layout_results.json").read_text())
    data = (
        {s: json.loads((directory / f"{s}.json").read_text()) for s in old}
        if directory
        else json.loads((root / "normal_parts_role_choice_results.json").read_text())
    )
    if data.keys() != old.keys() or any(
        v.keys() != old[s].keys() for s, v in data.items()
    ):
        raise ValueError("Incomplete coverage")
    result = {}
    for s, products in data.items():
        result[s] = {}
        for name, record in products.items():
            audit(record, old[s][name], methods=METHODS, control="held")
            if not 0 <= record["weight"] <= 1:
                raise ValueError("Invalid normal calibration")
            out = {"weight": record["weight"], "errors": record["good"]["errors"]}
            if "vacancy" in record:
                out["masks"] = {k: measure(record["vacancy"], k) for k in METHODS}
                study = record["vacancy"]
                out["confirmed"] = measure(
                    study,
                    "adjusted",
                    select=lambda masks, limit=study["limits"]["adjusted"]: (
                        "adjusted" if masks["adjusted"][2] < limit else "bounded"
                    ),
                )
            result[s][name] = out
    return data if directory else result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    print(
        json.dumps(
            run(Path("."), parser.parse_args().directory),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
