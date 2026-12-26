# Checking whether two ends and their connecting path belong together

Three good connector photographs accounted for 36,204 false pixels across the previous two runs. A large warning could reflect a rare but valid arrangement. A second problem was the outline of a damaged end. On structural photograph 023 the previous prediction covered 1,352 of 8,628 annotated pixels. On photographs 055 through 066 it often extended beyond the part.

## Learning from normal connections

The [path detector](STRAND.md) already finds pairs of separated regions connected by thin material. Only the connectors qualified in the five-product discovery experiment. The new network receives both region heights, the attachment positions and the color of the connecting material. It practices distinguishing real normal pairs from examples made by exchanging a region, attachment or color between normal photographs. Some exchanges happen to be valid. This makes its training signal imperfect.

For each end we also keep aligned examples of normal appearance. The detector compares the whole end and its most unusual local patch against those examples. It estimates the range of normal separation, the largest height ratio and the thickness of foreground material outside the two regions.

The network and the comparisons inform three decisions.

1. Clear a broad warning only when the relationship and both appearance errors are within their normal validation ranges and the scene has no unusually thick material outside the pair. This last condition protects a loose object between the two ends.
2. Redraw a broad warning around the more unusual end when both appearance errors exceed their validation maxima.
3. Expand a local warning when the larger end looks abnormal and the height ratio exceeds every normal training and validation pair, while the relationship remains plausible. This happened on photograph 023, increasing overlap to 8,490 pixels out of 8,628.

These are engineered decisions using measurements learned from normal photographs. The thresholds were selected after inspecting benchmark errors. The model receives no product name or fixed component coordinates. It leaves predictions unchanged when the pair cannot be measured or its separation falls outside the training range.

## Results on connectors

The comparisons below use archived predictions from the [previous integrated detector](JUNCTION.md). The columns give seeds 42 and 7 respectively.

| Decision | Structural Dice | Logical Dice | Complete structural misses |
|---|---:|---:|---:|
| Previous | 79.73 / 80.54% | 93.93 / 94.15% | 13 / 13 |
| Keep all broad alarms | 82.84 / 83.71% | 93.93 / 94.15% | 13 / 13 |
| Skip outline refinement | 84.06 / 84.46% | 94.14 / 94.32% | 13 / 13 |
| Skip expansion | 84.40 / 84.83% | 94.14 / 94.32% | 13 / 13 |
| Ignore the relationship score | 85.89 / 86.32% | 86.26 / 86.16% | 13 / 13 |
| All checks | **85.89 / 86.32%** | **94.14 / 94.32%** | **13 / 13** |

Removing the relationship score caused 40 complete logical misses in each run. Keeping it preserved the previous one and zero logical misses. Good images flagged fell from four to two and from three to one. Mean structural Dice per damaged photograph rose from 59.27% to 60.68% and from 60.25% to 61.65%.

## Sensitivity

The selected rule considers a warning broad enough to clear above one third of the typical smaller end area. A quarter raised pooled structural Dice to 86.41% and 86.79% but lost a correct detection on photograph 047 at seed 7. Increasing the normality cutoff from the 90th to the 95th percentile lost one logical detection in each run.

We repeated only the new network training with seeds 13 and 99. With the earlier stages held at seed 42, both yielded 85.89%. With those stages at seed 7, they yielded 84.59% and 86.32%. Seed 13 retained a large false alarm on good photograph 086. The structural target is sensitive to individual photographs and random initialization. Independent evaluation is still needed.

## Reproduction

Set ROOT to the connector dataset and OUT to an empty directory. The witness archive maps each seed string to its corresponding score file. Geometry uses the same photographs for every seed.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m normal_parts.connection_extent_check "$ROOT" "$OUT/extent.json.xz"
for seed in 42 7 13 99; do
    python -m normal_parts.connection_witness_check "$ROOT" "$seed" "$OUT/witness-$seed.json.xz"
done
for seed in 42 7; do
    python -m normal_parts.repeated_inspector_check "$seed" "$ROOT" "$OUT" --connections
done
python -m normal_parts.connection_results
python -m unittest tests.test_connection_witness
```

## Twenty additional starts

We held the earlier predictions fixed, repeated the four previously measured network fits and trained the relationship network with seeds 20 through 39. The four repeated fits matched every archived relationship score and the 90th percentile cutoff. All 20 additional fits cleared 85% structural Dice with the seed 42 baseline. With the seed 7 baseline, 13 cleared it. The remaining seven retained the warning on good photo 086. Every fit preserved the earlier logical and structural detection counts on defective images.

Averaging the score and cutoff of five consecutive networks gave four groups. All four passed with the first baseline and three passed with the second. Averaging still left one failure, so this remains a separate experiment.

In 5,000 paired resamples of good and damaged photographs, the middle 95% of structural Dice gains were 1.87 to 11.97 points and 1.97 to 11.17 points. The resulting scores exceeded 85% in 63.74% and 69.38% of resamples. The improvement is more consistent than the threshold crossing.

```bash
python -m normal_parts.connection_stability "$ROOT" "$OUT/stability.json.xz"
python -m normal_parts.connection_stability_results
```

## Integrated verification

Both full refits matched the route and three counts on all 624 connector evaluations. These counts measure annotated area, predicted area and overlap. Equal counts cannot establish identical pixel locations. The other four training collections did not have two consistently separated regions in the initial discovery check, so the [five-product comparison](FIVE_PRODUCT_PROGRESS.md) reuses their previous results.

```bash
python -m normal_parts.connection_results --live normal_parts_connection_live.json.xz
python -m normal_parts.connection_progress
```
