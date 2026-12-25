# Learning two inventories from the same photographs

The shared detector found two moving landmarks in normal screw bags. Separately, a compact object search found four repeated parts. Each group can look complete while something from the other group is absent. This matters for localization because the annotation for a missing loose part can cover almost the entire bag. The 48 logical masks larger than 50,000 pixels account for 95.48% of annotated logical pixels in this category. This size threshold is only for investigating errors.

## What changes during learning

[DualInventory](normal_parts/dual_inventory.py) runs the same selection procedure on each product. It sees normal training and validation photographs without a product name. A network assigns each compact part a value. The sum should vary less across real normal groups than when regrouping the parts randomly or fitting the network to shuffled groups. We require both comparisons to pass.

We then look for another population using the existing landmark detector. We require evidence of a stable count and variable positions. For each normal validation photograph we record the weakest expected landmark response. A response below the smallest observed value suggests a shortage. We use the area learned for freely moving parts to represent where the missing part could have been. This assumes both groups occupy the same space.

When exactly two landmarks recur, a second model tries to learn complementary appearances and typical lengths. If it passes its normal checks, its length predictions replace the earlier local predictions on images without an inventory alarm. A compact inventory correction takes priority over a landmark shortage. These priorities, the two-part restriction and the candidate generators remain engineered.

## Evaluation

Only screw bags passed selection at both seeds. The other four products kept the [previous masks](NEIGHBOR_STRIP.md). We compared 137 logical screw-bag defects and the clean images with seeds 42 / 7. Mean Dice gives every defective photograph equal weight. Pooled Dice includes predicted pixels on clean photographs.

| Screw-bag method | Mean logical Dice | Pooled logical Dice | No overlap | Clean alarms |
|---|---:|---:|---:|---:|
| Previous shared detector | 26.58 / 26.07 | 2.79 / 2.75 | 70 / 72 | 15 / 14 |
| Add compact count only | 35.13 / 34.60 | 38.65 / 38.43 | 59 / 61 | 15 / 14 |
| Add balance trained on shuffled groups | 49.22 / 46.11 | 75.85 / 70.03 | 43 / 46 | 15 / 14 |
| Add balance trained on real groups | 52.04 / 51.45 | 81.13 / 80.80 | 39 / 40 | 15 / 14 |
| Include compact surplus repairs | 59.95 / 59.42 | 81.50 / 81.20 | 27 / 29 | 15 / 14 |
| Repairs and paired lengths | 67.73 / 67.78 | 81.94 / 81.69 | 18 / 16 | 4 / 3 |
| Repairs, paired lengths and shortages | **76.31 / 76.31** | **95.03 / 94.78** | **12 / 13** | 4 / 4 |

Independent screw-bag refits produced byte-identical reports at each seed. The compact repairs reproduced all earlier saved repair counts. They left 12 of the 48 large defects without a compact prediction. All 12 had an unusually weak second landmark at both seeds. The paired length method already covered small pieces of several of these defects. The shortage check corrected the extent of those masks and recovered six / three complete misses. All remaining misses cover fewer than 11,000 pixels. Nine / ten are concentrated in images 042 through 064.

Across 561 logical cases, mean Dice rose from 31.00 / 29.72 to 43.14 / 41.99. Complete misses fell from 274 / 275 to 216 / 216. Clean alarms fell from 21 / 38 to 10 / 28 across 575 good photographs. This experiment evaluates logical localization only. The separate hybrid detector remains unchanged. We chose the experiment after inspecting benchmark errors, so independent generalization remains open.

## Can a second view prevent a false shortage?

Good image 081 triggered a bag-wide false alarm at both seeds. We compared the strongest response over four views with the minimum of the same statistic on normal validation images. Reflections changed no decisions. Shifting by half a detector cell horizontally, vertically and in both directions suppressed the large false mask at both seeds. At seed 42 a smaller false mask remained and pooled Dice rose to 95.99%. At seed 7 the shift also suppressed a correct shortage on image 070, reducing mean Dice to 75.61% and pooled Dice to 94.69%. We kept the original decision. Mean and median response checks vetoed the same shortages as the maximum in this sample.

## Reproduce

Run from the repository root with the five datasets and the project Python environment. The first two commands replay the committed counts and view scores. The loop refits the new branches from normal photographs. Earlier predictions are replayed from their archived pixel counts.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.dual_inventory_results
python -m normal_parts.dual_views_results
python -m unittest tests.test_dual_inventory
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
for seed in 42 7; do
    for root in "${roots[@]}"; do
        python -m normal_parts.dual_inventory_check "$seed" "$root" > "$out/${seed}_${root##*/}.json"
    done
    python -m normal_parts.dual_views "${roots[2]}" "$seed" > "$out/views_$seed.json"
done
python - "$out" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
views = json.loads(Path("normal_parts_dual_views_results.json").read_text())
for seed in ("42", "7"):
    data = {}
    for path in out.glob(f"{seed}_*.json"):
        data.update(json.loads(path.read_text()))
    (out / f"{seed}.json").write_text(json.dumps(data))
    assert json.loads((out / f"views_{seed}.json").read_text()) == views[seed]["screw_bag"]
    assert data == json.loads(Path("normal_parts_dual_inventory_results.json").read_text())[seed]
PY
python -m normal_parts.dual_inventory_results "$out" > /dev/null
```
