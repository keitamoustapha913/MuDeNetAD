# What belongs in each compartment?

Three normal-looking fruits can still make an incorrect breakfast box. A small amount of cereal beside the fruit is a different problem. The [earlier detector](INGREDIENT.md) sometimes accepted the first box and highlighted the entire fruit compartment in the second.

## Learning a count without fruit labels

From normal images we measure the distance from each colorful pixel to the nearest edge of the colorful area. Locations near the middle of a large object tend to score high. We average these distances across examples and look for peaks along the longer axis of each discovered compartment. Three peaks appeared in one compartment. We assign the surrounding pixels to the nearest peak along that axis.

A small neural network reads the color and texture distribution in each position. We reward it for distinguishing different appearances while keeping the sum of its predictions consistent across normal images. A confidence term discourages ambiguous assignments. The network has two possible types by design. It receives no fruit names, coordinates, target counts or defect annotations.

A first version with reduced-resolution boundaries and three starts failed the normal consistency check for seed 7. We kept the original compartment outlines and compared six consecutive starts per seed. We choose the smallest worst-case count error on normal training and validation photos and reject a model with error of half an object or more. Both fits discovered a one-to-two split. The largest soft count errors were 0.184 and 0.207 across 351 training and 62 validation boxes.

An unusually empty position gets a warning. A type with too many members gets a warning over its occupied positions because the observations alone cannot tell which one is extra. For a fully occupied set we require a soft count discrepancy greater than 0.75.

## Finding a small spill

A second classifier learns the original region of a patch from its color and texture. The training labels come from the interiors of the [learned material regions](REPEATABLE.md) and surrounding background. We measure the share of each material inside every region of normal validation photos.

Applying local masks everywhere broke several good predictions for entirely missing contents. We therefore look for a foreign material from a different compartment in an undivided region where at least half the usual native probability remains. Its excess above the normal median must exceed both two percentage points and twice the normal peak deviation. We mark the pixels where that foreign material is the most probable class. This local warning takes priority over an inventory warning.

The stage can add a warning to a silent photo or refine a previous whole-compartment warning for a learned inventory. It preserves prior alerts covering other regions. These selection rules and thresholds are manually chosen.

## Results

| Measurement | Seed 42 before → after | Seed 7 before → after |
|---|---:|---:|
| Box logical Dice | 74.77% → 82.30% | 74.29% → 81.14% |
| Box mean logical Dice per photo | 66.47% → 76.53% | 68.10% → 77.15% |
| Complete logical misses out of 83 | 9 → 4 | 8 → 4 |
| Good box alarms | 1 → 2 | 2 → 2 |
| Box structural Dice | 51.12% → 51.53% | 46.47% → 47.32% |
| Box combined Dice | 68.33% → 74.13% | 67.34% → 72.53% |
| Five-product logical Dice | 84.41% → 86.16% | 84.23% → 85.86% |
| Five-product combined Dice | 79.20% → 80.85% | 78.65% → 80.17% |

Type warnings alone reached 78.84% and 77.78% logical Dice on boxes. Empty-position warnings alone reached 76.74% and 76.20%. Using all count warnings without the confidence check and keeping the same spill detector raised three and four false alarms on good boxes. The selected combination raised two at each seed, including an additional alarm on good photo 026 at seed 42. Neither run reduced the 55 complete physical misses out of 90 damaged boxes. Repeating the full box fit produced byte-identical compressed reports at both seeds.

## Reproduction

Run `python -m normal_parts.intruder_results` to replay the saved counts. To refit the eligible collection, create an empty output directory and run the following.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.intruder_check .artifacts/cross/breakfast_box OUTPUT_DIR
python -m normal_parts.intruder_results OUTPUT_DIR
```

The check verifies the prior subdivision against the archive. Breakfast boxes alone qualified for the earlier five-collection material stage. The other four collections retain the [previous predictions](LAYER_EXTENT.md). The combined numbers are a replay using saved overlap counts. Test failures influenced the design. These experiments do not establish blind generalization.
