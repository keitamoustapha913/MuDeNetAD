# Does fine texture reveal damage missed by color?

A patch of packaging can look rough while all of its colors remain familiar. The [shared color experiment](SHARED_PATCH_PALETTE.md) touched only 6 / 9 of 90 damaged breakfast boxes and 22 / 26 of 82 damaged screw bags. We tested how many previously missed defects a texture network could locate on those same photos. This is a separate development experiment. It leaves the main inspector unchanged.

## Learning from healthy photos

We keep the same training split and the same small neural classifier as the color experiment. Each product supplies 192 healthy reference photos and 96 additional healthy photos for simulated damage. The network receives no product names, part coordinates or defect annotations.

1. At a long edge of 640 pixels, smooth the grayscale image over widths of 3, 9 and 25 pixels. Measure how much detail disappears between consecutive levels, starting with the original grayscale image. Average those absolute differences down to a long edge of 160 and take the logarithm after adding one. This keeps evidence of tiny changes that would cancel out if we shrank the image first.
2. Record which combinations of fine, medium and coarse detail appear anywhere on the healthy product. Also record which fine and medium detail levels occur at each brightness. At inspection time measure the distance to the nearest occupied bin in each table. A third measurement compares brightness and all three detail levels with their usual joint variation at the same position.
3. For each of these three measurements use the value at the pixel and averages over widths of 5, 11 and 23. The classifier learns from these twelve numbers. To test how much position contributes, retrain with the four position-dependent inputs zeroed and do the same at inference.
4. On each additional training photo, choose an ellipse and either shuffle its original gray values, fill it with one value sampled from the ellipse, or blur it. Each operation occurs 32 times per product. Shuffling preserves the exact intensity histogram inside the ellipse. The other operations can change it. Edited regions can look normal, and changes can affect texture measurements beyond their boundaries.
5. Train a shared model on all five collections. Separately exclude each target from texture weight updates. Target-specific healthy reference photos and validation remain available. The color model always trains on all five products, including in the combined comparison with excluded texture weights.

## Reading the comparisons

An alarm needs a score above zero and the highest healthy validation response for that method and product. For neural scores, retain connected positive regions containing such a peak. A direct comparison uses only the five-pixel average distance to the healthy combinations of three detail levels and grows through values above half the validation maximum.

The [full report](shared_patch_grain_results.txt) gives the following methods for each seed.

| Name | What it measures |
|---|---|
| shared | Previous shared tint network |
| distance | Direct texture distance |
| grain | Shared neural texture model |
| portable | Texture model with position inputs removed |
| excluded | Texture model trained on the other four products |
| plus_* | Union of the named mask with the shared color mask |

Gains and losses compare each prediction with the color model on the same photo. A hit requires at least one correct pixel. A union preserves all prior hits by construction and can still worsen Dice by including too much healthy material. Pooled Dice includes false positives on healthy photos. Mean Dice averages the defective photos with equal weight. The same 575 healthy photos appear in each group and are counted once per comparison.

## What improved?

Each pair shows seeds 42 and 7. Mean scores below use the per-product photo counts to weight the reported means.

| Detector | Logical hits of 561 | Mean logical Dice | Physical hits of 432 | Mean structural Dice | Healthy alarms of 575 |
|---|---:|---:|---:|---:|---:|
| Color | 115 / 113 | 10.43 / 10.05% | 140 / 143 | 13.43 / 14.85% | 19 / 13 |
| Texture network alone | 44 / 47 | 4.29 / 4.86% | 28 / 31 | 2.86 / 3.23% | 8 / 9 |
| Color plus direct texture distance | 119 / 117 | 10.49 / 10.11% | 143 / 144 | 13.79 / 14.90% | 31 / 26 |
| Color plus shared texture network | 130 / 129 | 12.29 / 12.10% | 148 / 153 | 13.69 / 15.23% | 25 / 20 |
| Color plus target-excluded texture network | 129 / 129 | 12.26 / 12.01% | 145 / 150 | 13.37 / 14.77% | 24 / 18 |

The shared texture network alone lost 120 / 122 physical hits relative to color. Combining predictions instead added 8 / 10 physical hits and 15 / 16 logical hits, with 6 / 7 additional healthy alarms. Even after combination, more than half of the damaged products were missed. These results do not establish that texture is sufficient to identify the cause of a logical defect.

| Product | New logical hits | New physical hits | Structural Dice with color only | Structural Dice with both networks |
|---|---:|---:|---:|---:|
| Juice bottle | 4 / 4 | 0 / 0 | 53.589 / 54.381% | 53.333 / 54.095% |
| Breakfast box | 0 / 0 | 1 / 2 | 4.979 / 5.641% | 5.496 / 6.259% |
| Screw bag | 5 / 5 | 2 / 1 | 30.447 / 31.429% | 24.957 / 25.476% |
| Pushpins | 0 / 0 | 3 / 4 | 7.365 / 9.708% | 7.521 / 9.914% |
| Splicing connectors | 6 / 7 | 2 / 3 | 38.265 / 37.753% | 35.765 / 37.281% |

The last two columns use pooled pixels. On screw bags, the extra physical hits came with substantially worse outlines. Five additional logical bag hits per run still left pooled logical Dice below 0.25%. A texture change may touch a tiny part of the annotated area without explaining what is missing.

## Does position matter?

On bottles, removing position inputs reduced the additional logical hits from four to one in both runs. Pooled logical Dice was 38.812 / 37.928% for color, 40.680 / 40.078% with position-free texture added, and 45.983 / 45.373% with the full texture network added. Knowing what usually appears in a location helped in this comparison. The position-dependent features also supply local brightness information and use a different distance measure, so this is not a pure test of coordinates.

Across all five products the position-free texture model added 9 / 7 logical and 5 / 5 physical hits to color, with 4 / 3 extra healthy alarms. The full texture model gained more hits in each run and cost more healthy alarms. The next comparison should test whether matching the same material across nearby positions reduces false warnings on moving parts. Test feedback informed this development study. A blind evaluation remains necessary.

## Reproduction

The first evaluation and the repeat with position removal agreed on all 210 common rows. The 30 color baseline rows reproduced the prior hits, healthy alarms and both Dice measures. Across all 270 final rows the hit count equals baseline hits plus gains minus losses. Combined hits, gains and losses equal the sums of the two defect groups.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=65536
.artifacts/vision/bin/python -B -m normal_parts.shared_patch_grain \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_patch_grain_results.txt -
.artifacts/vision/bin/python -B -m unittest tests.test_shared_patch_grain tests.test_shared_patch_palette
```
