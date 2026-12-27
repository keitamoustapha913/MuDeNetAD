# How far does discoloration extend?

The [patch comparison](SITE_OUTLIER.md) improved breakfast boxes. An exploratory test using patches from corresponding positions within the closest appearance group recovered only one missed bottle and added false alarms on connectors. Bottle 052 suggested a different problem. The original prediction touched only 2,624 of 37,211 discolored pixels in the first run. A mixture can remain close to familiar colors in some parts of a bottle, causing an outline to stop early.

## Comparing colors across the learned material region

Use the [normal material classifier and boundary](SITE_FILL.md) at both training starts. Both must identify the same scan direction, detect material and place its boundary within the normal tolerance. Only bottles produced a usable material model among the five products. The scan direction and extent come from the normal references.

Align the photos to the normal silhouette. In the first model's material template, keep rows from the learned boundary onward with at least five usable pixels. For each such row, take the median color over the material and learn the median profile of each normal appearance group. Measure the distance to the closest group's color independently on each row. Divide by the 95th percentile of that distance on good validation photos, with a floor of eight color units.

Take a running median over five rows. Divide the resulting profile into thirds and record the strongest response in each third relative to its validation maximum, with a denominator floor of one. If all three ratios exceed two, use the aligned full material outline. Otherwise keep the previous prediction. This check can bridge an obscured section. It does not show that every intervening pixel is discolored. The thresholds and thirds are engineered choices informed by test failures.

## Results on bottles

Paired values give the underlying runs at seeds 42 and 7. Both use the same two material classifiers and the same profile decision.

| Rule | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Good alarms |
|---|---:|---:|---:|---:|
| Previous | 85.26 / 85.32 | 57.43 / 59.59 | 81.85 / 82.10 | 1 / 1 |
| Whole area on either end | 76.81 / 76.75 | 52.40 / 54.63 | 73.20 / 73.46 | 2 / 2 |
| Trim to thirds according to signal | 79.74 / 79.70 | 65.88 / 68.55 | 78.03 / 78.33 | 2 / 2 |
| Both ends | 85.26 / 85.32 | 66.06 / 67.74 | 82.75 / 82.98 | 1 / 1 |
| All three bands | 85.26 / 85.32 | 66.06 / 67.74 | 82.75 / 82.98 | 1 / 1 |

The middle check made no measurable difference on this benchmark. The retained rule requires evidence throughout the profile. It fired on four damaged bottles. In run 42 it improved 045, 052 and 055 and reproduced the area and intersection on 056. On 052 the new outline covers 34,523 true pixels and includes 10,675 extra pixels. Physical misses remained at 36 of 94 in each run.

Across five products the experimental pipeline reached 85.99% / 85.76% logical, 71.40% / 70.52% structural and 84.78% / 84.61% combined Dice. Mean structural Dice per damaged photo reached only 38.42% / 38.88%. All five structural targets remain open. No connector correction was adopted.

## Reproduction

The first command takes the five data directories in a shell array named roots. It reuses the saved boundary estimates. The second runs from the committed counts.

```bash
python -m normal_parts.site_gradient_check "${roots[@]}"
python -m normal_parts.site_gradient_results
python -m unittest tests.test_site_gradient tests.test_site_fill
```

A separate live fit retrained both material classifiers and recomputed the profiles. All 330 bottle decisions and the four proposed intersection and area counts matched the seed 42 replay. This used placeholders for unchanged incoming predictions and did not retrain the entire pipeline.
