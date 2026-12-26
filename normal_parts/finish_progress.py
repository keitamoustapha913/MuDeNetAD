"""Verify the finish correction after the dim-material stage."""

import json
from pathlib import Path

from .abundance_progress import verified_rows
from .color_distance_results import verify_live
from .dim_progress import progress as dim_progress
from .finish_results import evaluate, replay
from .fragment_progress import summarize_products
from .patch_balance_results import read
from .repair_audit import change


def progress(root):
    dim_progress(root)
    evaluate(root)
    products, _ = verified_rows(root)
    prior, dim, live, material = [
        read(root / f"normal_parts_{name}.json.xz")
        for name in ("trim_live", "dim_live", "finish_live", "density_live")
    ]
    edits = read(root / "normal_parts_compact_finish.json.xz")["runs"]
    if any(d.keys() != products.keys() for d in (prior, dim, live, material, edits)):
        raise ValueError("Unpaired full fits")
    effects = {}
    for s, rows in products.items():
        old = dim[s]["images"]
        if any(m and old[k] != prior[s]["images"][k] for k, m in edits[s].items()):
            raise ValueError("Cannot reuse a changed input")
        new = replay(old, edits[s])["surface"]
        verify_live(live[s], "mobile", new)
        effects[s] = {
            "finish": change(old, new),
            "both": change(prior[s]["images"], new),
        }
        rows["breakfast_box"] = material[s]["images"]
        rows["screw_bag"] = new
    result = summarize_products(products)
    result["finish"] = effects
    return result


if __name__ == "__main__":
    print(json.dumps(progress(Path(".")), allow_nan=False))
