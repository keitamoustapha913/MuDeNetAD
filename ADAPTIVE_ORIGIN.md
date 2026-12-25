# Learning how many material regions to inspect

The [earlier shared detector](RANK_SURPLUS.md) returned no mask on 62 / 66 of 83 breakfast-box logical defects at seeds 42 / 7. Cases with zero overlap accounted for 69.8% / 75.8% of annotated logical pixels. A landmark can be present while material elsewhere in the package is missing or out of place.

## Predicting where a patch came from

We reuse the [patch location network](normal_parts/patch_origin.py). It sees local color and texture and predicts which of 64 coarse image locations supplied the patch. Training labels come from the normal photographs themselves. Similar materials produce similar distributions over possible locations. Clustering their average distributions gives a map of regions without specifying any compartment coordinates.

The [adaptive version](normal_parts/adaptive_origin.py) tries two through eight regions, with twelve clustering starts per count. For each normal validation photograph we measure how many patches are assigned to their expected region, take the weakest region's fraction and average it across photographs. A region counts as variable when color variation between photographs exceeds twice the local detail lost by smoothing. We keep the finest partition with agreement above 90% and at least two variable regions.

| Regions | Breakfast-box agreement at 42 / 7 |
|---|---:|
| 2 | 94.64% / 96.98% |
| 3 | 94.40% / 93.80% |
| 4 | 92.92% / 92.39% |
| 5 | 89.50% / 89.07% |
| 6 | 79.28% / 80.03% |
| 7 | 77.77% / 78.44% |
| 8 | 76.07% / 76.43% |

Both fits selected four regions. Regions may include background. Only breakfast boxes passed both checks across the five products. A prior fixed four-region experiment already worked for this category. This experiment removes the fixed region count and tests integration into the shared detector. It cannot establish that the selector chooses correctly for other products.

## Localizing missing and misplaced materials

We mark misplaced patches only when a region's agreement falls below its normal validation range with a three-standard-deviation allowance. Inside each variable region we also cluster normal colors and measure how much each color occurs in neighboring patches. If a color's concentration falls below half its normal minimum while location agreement remains normal, we mark the region. All proposals replace the earlier mask when present. The fill control keeps earlier nonempty masks intact.

| Breakfast-box logical method | Mean Dice 42 / 7 | Pooled Dice 42 / 7 | Misses 42 / 7 |
|---|---:|---:|---:|
| Earlier detector | 15.07 / 11.25 | 25.89 / 22.03 | 63 / 70 |
| Misplaced patches | 48.57 / 44.43 | 65.62 / 63.30 | 27 / 34 |
| Missing material | 36.89 / 35.57 | 50.37 / 47.32 | 46 / 47 |
| Both, fill empty masks only | 66.05 / 66.06 | 73.61 / 71.19 | 11 / 15 |
| Both, mark entire affected regions | 62.99 / 63.28 | 62.97 / 63.96 | 10 / 11 |
| Both, localize misplaced patches | 70.38 / 68.76 | 78.59 / 76.24 | 10 / 11 |

All six methods flagged 1 / 6 clean breakfast boxes. Earlier decisions on the other products were unchanged.

## Inspecting the contents of a region

[OriginInventory](normal_parts/origin_inventory.py) refits the partition and uses [RegionInventory](normal_parts/patch_origin.py) when the same variable region consistently contains the learned landmarks. A network learns to distinguish recurring object types and checks their counts on normal validation images. When an excess type is confidently identified, we project its typical footprint. If every detected part belongs to an excess type, the entire affected region is marked.

A [transfer model](normal_parts/region_transfer.py) checks whether an unfamiliar patch inside the region resembles material from elsewhere. Two of three checks must agree on a local insertion and it cannot override a complete exchange. Finally, if the prediction is still empty, the [substitution check](normal_parts/region_substitution.py) looks for simultaneous shortages and excesses of material distributed across a region. The previous landmark prediction remains the fallback when all these checks abstain.

Both seeds learned one instance of one type and two of another. The checks below build on the adaptive material masks. The inventory threshold is a fraction of the learned classifier margin.

| Breakfast-box logical method | Mean Dice 42 / 7 | Pooled Dice 42 / 7 | Misses 42 / 7 | Clean alarms 42 / 7 |
|---|---:|---:|---:|---:|
| Material regions | 70.38 / 68.76 | 78.59 / 76.24 | 10 / 11 | 1 / 6 |
| Any predicted count mismatch | 77.34 / 76.81 | 82.90 / 81.73 | 3 / 3 | 2 / 7 |
| Full margin | 77.68 / 75.09 | 84.25 / 81.59 | 4 / 6 | 1 / 6 |
| Half margin | 77.68 / 77.20 | 84.25 / 82.71 | 4 / 4 | 1 / 7 |
| Half margin and local transfer | 80.34 / 80.11 | 85.21 / 83.72 | 1 / 1 | 1 / 7 |
| Add distributed substitutions | **81.27 / 81.04** | **85.33 / 83.87** | **0 / 0** | 1 / 7 |

The final substitution check recovered image 006 at both seeds. It also replaced the earlier prediction on 069 with a mask wider than the annotation. The half-margin rule added a false alarm on good image 026 at seed 7. Zero misses means that some predicted pixels overlapped the annotation in each image. It does not imply perfect outlines.

Across all 561 logical cases, mean Dice rose from 44.89 / 43.74 before material discovery to 54.68 / 54.07. Pooled Dice rose from 64.28 / 62.96 to 75.11 / 73.92. Complete misses fell from 207 / 206 to 144 / 136. Alarms on 575 clean images changed from 10 / 28 to 10 / 29. This experiment evaluates the shared logical detector only. The higher-performing hybrid system is unchanged.

Repeated breakfast-box fits produced byte-identical inventory reports at both seeds. The replay verifies the selected partition, material counts and coverage against the separate material runs. Training and calibration used normal images. Test errors informed development, so a blind test is still needed. The range of region counts, agreement threshold, color clusters, transfer votes and precedence rules remain engineered.

## Reproduce

From the repository root in the project environment, the following commands refit both stages. The earlier landmark predictions are replayed from saved counts. To check the committed results alone, run the two results modules without arguments.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
for stage in adaptive_origin origin_inventory; do
    for seed in 42 7; do
        for i in "${!roots[@]}"; do
            python -m "normal_parts.${stage}_check" "$seed" "${roots[i]}" > "$out/${seed}_$i.json"
        done
        python - "$out" "$seed" <<'PY'
from pathlib import Path
import json, sys
d, seed = Path(sys.argv[1]), sys.argv[2]
group = {}
for i in range(5):
    group.update(json.loads((d / f"{seed}_{i}.json").read_text()))
(d / f"{seed}.json").write_text(json.dumps(group))
PY
    done
    python -m "normal_parts.${stage}_results" "$out" | cmp - "normal_parts_${stage}_results.json"
done
python -m unittest tests.test_adaptive_origin tests.test_origin_inventory
```
