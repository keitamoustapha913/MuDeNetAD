# Where the location model loses defects

The [coordinate model](SHARED_COORDINATE_FIELD.md) found part of only eight physical defects in each run. We kept both trained networks and their score maps fixed for the comparisons below. The same decision rules ran on all five products. These are standalone development results. They do not change the [main inspector](FIVE_PRODUCT_PROGRESS.md#shared-inspector-results).

## Following each defect through the decision

Consider a scratch next to a shiny edge. The scratch might never reach the initial cutoff, the edge might receive a higher score, or the scratch might win and still fall below the final warning limit. Each case calls for a different correction.

Every defective photo goes into one group. We count any overlap of at least one pixel as a hit. Each pair shows seeds 42 and 7.

| Outcome using the original model | Logical, 561 photos | Physical, 432 photos |
|---|---:|---:|
| No candidate overlaps the defect | 131 / 131 | 180 / 185 |
| A candidate overlaps but another region wins | 127 / 123 | 132 / 125 |
| The winner overlaps but fails the warning limit | 237 / 244 | 112 / 114 |
| The accepted winner overlaps | 66 / 63 | 8 / 8 |

The warning limit lost the most logical defects. For physical defects, the largest loss came earlier, when no candidate covered the damage. On connectors 56 / 57 of 85 physical defects had no overlapping candidate. Changing the final warning limit cannot recover those cases.

## How the corrections work

1. **Keep prior warnings.** The original method joins nearby cells that exceed the 99th percentile of healthy validation scores. It selects the region with the largest sum of excess scores. A warning must beat the strongest region in any healthy validation photo.
2. **Compare each location with its own healthy history.** A reflective seam can produce high scores even on intact products. On previously silent photos, divide each score by the largest healthy response observed at that location, smoothed over a three by three neighborhood. A shared floor at the healthy 75th percentile protects quiet locations. When calibrating, leave the current photo out of the location maximum. Recompute the cell cutoff and region limit on the resulting scores.
3. **Check for unusual variation.** On photos still silent, compress large scores with a logarithm and compare each location with its normal mean and standard deviation. Add a tenth of the average variance to stabilize the estimate. Exclude each calibration photo from its own reference statistics. This check also requires the winning region to beat the largest healthy validation response.

All three passes rely on normal photos. Their order and scoring rules are hand-designed. Trying several checks gives a healthy product more chances to trigger an alarm. The maximum in validation does not guarantee zero alarms on new images.

## Which changes helped?

| Method | Logical hits of 561 | Physical hits of 432 | Healthy alarms of 575 |
|---|---:|---:|---:|
| Original | 66 / 63 | 8 / 8 | 1 / 1 |
| Original with a looser 95th percentile warning limit | 147 / 149 | 32 / 31 | 21 / 22 |
| Location maximum alone | 124 / 126 | 25 / 26 | 3 / 3 |
| Location maximum with looser limit | 178 / 178 | 61 / 61 | 72 / 70 |
| Location maximum with region scores divided by square root of area | 107 / 108 | 22 / 23 | 5 / 3 |
| Original followed by location maximum | 129 / 129 | 26 / 27 | 4 / 4 |
| All three checks | 131 / 131 | 27 / 28 | 4 / 4 |

The looser decision limits recovered more defects at a substantial cost in healthy alarms. We retained the stricter sequence for this comparison because it preserved all earlier warnings and added only three healthy alarms. The last pass recovered two logical connector cases and one damaged pushpin per run. Checking unusually low scores too produced the same aggregate hit and alarm counts.

## Results with all three checks

| Product | Logical Dice | Physical Dice | Combined Dice | Logical hits | Physical hits | Healthy alarms |
|---|---:|---:|---:|---:|---:|---:|
| Juice bottle | 23.891 / 24.799% | 14.878 / 15.291% | 22.740 / 23.588% | 72 / 74 | 14 / 15 | 0 / 0 |
| Breakfast box | 58.294 / 57.988% | 19.970 / 19.872% | 51.040 / 50.724% | 40 / 40 | 10 / 10 | 0 / 0 |
| Screw bag | 0.119 / 0.000% | 1.304 / 1.400% | 0.150 / 0.034% | 2 / 0 | 1 / 1 | 1 / 1 |
| Pushpins | 0.865 / 0.851% | 1.716 / 1.599% | 0.894 / 0.878% | 13 / 13 | 2 / 2 | 3 / 3 |
| Splicing connectors | 3.043 / 3.046% | 0 / 0% | 2.881 / 2.884% | 4 / 4 | 0 / 0 | 0 / 0 |

Bottles and breakfast boxes account for most gains. The two runs still missed every damaged connector. Large improvements in the number of photos touched can coexist with poor outlines. The next priority is to identify candidate defects before collapsing the 40 measurements into one average per grid cell. This would test whether a small change in a single measurement is being diluted. Development used benchmark feedback. Blind generalization remains unproven.

## Reproduction

Run from the repository root. The temporary cache uses about 236 MB. The cache stores unrounded network scores, source paths and image sizes. Both decision reports verify the previous scores before accepting new results.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag .artifacts/five/pushpins .artifacts/five/splicing_connectors)
python -B -m normal_parts.shared_field_cache .artifacts/fields "${roots[@]}"
python -B -m normal_parts.shared_field_regions_report verify .artifacts/fields "${roots[@]}"
python -B -m normal_parts.shared_field_variation_report verify .artifacts/fields "${roots[@]}"
```

The [region report](shared_field_regions_results.txt) and [variation report](shared_field_variation_results.txt) list product, network seed, method, logical Dice, logical hits, structural Dice, physical hits, combined Dice, healthy alarms and mean Dice per damaged photo. Stage rows list the four outcomes in the order of the first table. The three-check sequence is named `after_both_high`.
