# Finding a flipped component

A connector assembly has a wire and two end pieces. When one end is upside down, the earlier detector could highlight most of the assembly. On one photograph it highlighted 58,199 pixels, including 4,289 of the 7,905 defective pixels. Comparing the ends individually reduced the warning to 8,989 pixels and increased the overlap to 7,699.

## How the detector learns

The [component detector](normal_parts/island_appearance.py) looks for thick regions brighter than the 35th percentile of grayscale values in a sample of normal photographs. It uses a distance transform with a radius of one sixteenth of the shorter image dimension. Both settings are engineering choices. No product name, number of objects or location is supplied.

The sampled photographs must all yield the same count of at least two regions. The count must hold on at least 98% of training images and every normal validation image. Only the connectors passed among these five products. They yielded two regions. The detector abstains if the count changes during inspection, leaving the [previous detector](COLOR_MAJORITY.md) to handle missing parts.

Each oriented region becomes a 12 by 12 color image. A small neural network practices reconstructing each healthy crop from a noisy copy through eight hidden values. A separate comparison finds the closest healthy crop in the training collection. Each method uses its own maximum error on normal validation images. When a component exceeds that limit, the detector highlights its oriented rectangle in place of the previous prediction.

## Which comparison worked best?

Each pair shows seed 42 / seed 7. The test set contains 85 physically damaged connectors.

| Connector method | Pooled structural Dice | Mean per damaged image | Complete misses |
|---|---:|---:|---:|
| Previous detector | 31.42 / 41.34% | 28.73 / 33.15% | 34 / 32 |
| Neural reconstruction | 54.02 / 61.44% | 35.11 / 39.50% | 32 / 30 |
| Closest healthy example | 61.76 / 65.76% | 37.58 / 40.81% | 31 / 30 |

The closest example flagged all 12 flipped assemblies. Requiring agreement with the network produced the same scores as neural reconstruction alone. The simpler comparison won and is used by `IslandInspector`. The gain comes from comparing individual components. There is no evidence here of a benefit from the neural model over direct comparison.

On both runs the new check fired on 18 damaged connectors and no clean or logically defective photographs. The previous false alarms remain. Six smaller defects received broad warnings. For example, on a component with one displaced lever, the rectangle covered 12,090 pixels for a defect of 2,259 pixels. Finer localization within each region remains necessary.

Across the five products, pooled structural Dice rose from 70.18 / 70.85% to 73.82 / 72.98%. Logical Dice stayed at 91.31 / 91.22%. Combined Dice reached 89.79 / 89.55%. The [five-product summary](FIVE_PRODUCT_PROGRESS.md) reports individual results. We examined benchmark failures and selected the comparison retrospectively. Independent generalization remains untested.

## Reproduce the experiment

The [archive](normal_parts_island_appearance_results.json.xz) contains all product decisions and the component comparisons, including thresholds 1.5 and 2 times the validation maximum. The report replays these decisions over saved upstream counts. The selected key is `nearest_1`.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
python -m normal_parts.island_appearance_check "$out" "${roots[@]}"
python -m normal_parts.island_appearance_results "$out" | cmp - <(xz -dc normal_parts_island_appearance_results.json.xz)
python -m normal_parts.island_appearance_results
python -m unittest tests.test_island_appearance
```
