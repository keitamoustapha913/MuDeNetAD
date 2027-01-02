# Finding a colored fragment near a reflection

Two damaged bottles had a small object floating at the liquid surface. A network trained to recognize unusual neighborhoods noticed one of them but also reacted strongly to bright reflections on healthy bottles. Brightness alone gave an unreliable warning. Both fragments had unusually strong color for their location.

## How the check works

1. Learn how colorful each place can be from the first 96 healthy training photos. At each point, subtract the lowest color channel from the highest. A white reflection can be bright and still have a small difference. Use the maximum across photos and a five-by-five neighborhood at a 160-pixel long edge to allow for slight shifts.
2. Measure the excess over that reference and smooth it. Separately, use the [patch network](SHARED_PATCH_MIXTURE.md) to score how well the center fits its surroundings. Weight the excess by the network score after applying softplus, which gives a positive weight.
3. Learn two upper limits using all remaining healthy training photos and the healthy validation split. Record the largest excess and largest weighted excess independently. Both must exceed their respective limits **at the same point**.
4. Only inspect photos the preceding detector left blank. Starting at an accepted point, follow connected pixels above half the excess limit and resize the outline to the evaluation grid.

The same procedure runs on each product. The new check receives no product identity or part coordinates. The color statistic, neighborhood size, connection rule and combination of evidence are engineered. The network learns the neighborhood score. Locations remain relative to the camera, so a change of viewpoint can invalidate the reference.

## What each part contributes

A color-only warning on healthy screw bag 049 covered 460 pixels in each run. Both neural checks rejected it. The [stand-alone experiment](SHARED_PATCH_MIXTURE.md) found that the mixture method often pointed more accurately at physical damage, but it also produced more healthy alarms. Here we use the shuffle network as the second check. The reports also include the mixture alternative.

The two neural alternatives gave the same aggregate results here. Both accepted bottle 024 twice. They rejected 014 in the second run, a genuine cost of requiring stronger evidence. Color alone recovered both bottles in both runs but added the screw bag false alarm.

| Bottle | Damaged pixels | Highlighted pixels | Correct pixels | Dice |
|---|---:|---:|---:|---:|
| 014, seed 42 | 1,870 | 220 | 186 | 17.80% |
| 014, seed 7 | 1,870 | 0 | 0 | 0.00% |
| 024, both seeds | 691 | 284 | 257 | 52.72% |

Only the colored part stands out. On 014 the first run recovered less than a tenth of the annotated area. A larger connected object can extend well beyond the most colorful pixels. The method also misses neutral objects and can struggle where many colors normally occur.

| Bottle measure, seeds 42 / 7 | Previous | With neural confirmation |
|---|---:|---:|
| Physical hits out of 94 | 89 / 88 | 91 / 89 |
| Mean structural Dice | 74.860 / 74.313% | 75.610 / 74.874% |
| Pooled structural Dice | 86.518 / 86.446% | 86.563 / 86.473% |
| Combined Dice | 86.846 / 86.314% | 86.852 / 86.318% |

Across five products the physical hit count rose from 412 / 409 to 414 / 410 of 432. Logical predictions and healthy warnings were unchanged. Benchmark photos guided the investigation. The evidence covers two distinct fragments on this development set. It cannot establish transfer to a new product.

## Verification and reproduction

The [seed 42 report](shared_chroma_context_42.txt) and [seed 7 report](shared_chroma_context_7.txt) show seed, product, comparison, logical Dice, logical hits, structural Dice, physical hits, combined Dice, healthy alarms and, for recomputed rows, mean structural Dice. The live inspector uses the shuffle row. Prior is the [previous inspector](SHARED_THREAD_EXTENT.md). The color row removes neural confirmation and mixture changes the network training recipe.

We used saved upstream predictions for four products, checked their aggregate scores against the previous reports and compared the packed masks before and after the change. A separate refit using just the live shuffle network matched every saved mask for those four products in both runs. An initial check assumed that both bottles would be recovered in both runs. The mask comparison showed that only 024 changed in the second run. Every defective pushpin photo already had a nonempty prediction, which this check cannot change. All 138 healthy pushpin photos per seed were checked again and remained blank. Their archived product scores are carried forward.

To regenerate the earlier predictions as well, run from the project root. For live use, supply all healthy training images in sorted order or pass the remaining training images through the extra argument after the first 96. Omitting these extra calibration photos can change the limits.

```bash
set -eo pipefail
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_chroma_context_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors} \
    | diff -u "shared_chroma_context_${seed}.txt" -
done
```
