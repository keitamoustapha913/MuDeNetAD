# Does each patch belong in its usual place?

After the [connector experiment](SITE_CROSS_PATCH.md), bottles and breakfast boxes accounted for 79 of 102 and 79 of 99 complete logical misses. We compared the same patch learning method on these two products with the earlier checks for each kind of region.

## Discovering the regions

One path learns [material regions](REPEATABLE.md) by finding color and texture differences that recur across good photographs. On breakfast boxes it found three regions. The other path learns [variant agreement](MODE_ISLANDS.md) and [moving patches](MODE_TRACKS.md). On bottles it found two labels. The variant check compares a prediction from the inner patch with a prediction from the surrounding material. It can warn even when both labels are present.

The region classifier takes 128 samples per region per healthy training photo, plus 128 from outside the regions. A sample contains color, saturation and local detail measurements at two scales. Its label comes from the region where we collected it. No ingredient names or manually supplied coordinates enter training. We align moving layouts before sampling.

At inspection time we average the probability of the expected class over the interior of each region. We compare three lower limits derived from healthy validation scores.

- **Minimum** uses the lowest score.
- **Margin** subtracts the gap between the median and minimum from the minimum again.
- **Half** uses half the minimum.

A low score marks the region. For moving parts we include the learned range of motion. A classifier that knows where a patch belongs can still miss a substitution within a mixture. It also cannot distinguish a small change from damage to the entire region using the average alone.

## Reproduction

The first command evaluates all five products and both seeds. The second isolates the patch classifier on both supported layouts, without variant or grid warnings. It tests a single network with separate output classes for each discovered region and each layout's background. The smaller sample pool determines the number of examples per class. A shuffled control randomly reassigns the inputs to those labels. The third command isolates the mixture experiment on breakfast boxes.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --regional
python -m normal_parts.site_region_joint "$JUICE" "$BREAKFAST"
python -m normal_parts.site_region_mixture "$BREAKFAST"
```

All pairs below show seeds 42 and 7. A complete miss means zero intersection with the marked problem. Pooled Dice includes healthy false positives.

## Can one classifier recognize both layouts?

| Product and classifier | Minimum logical Dice (%) | Minimum misses | Minimum healthy alarms | Margin logical Dice (%) | Margin misses | Margin healthy alarms |
|---|---:|---:|---:|---:|---:|---:|
| Bottle, separate | 50.96 / 49.97 | 73 / 67 | 3 / 4 | 50.85 / 50.07 | 82 / 77 | 0 / 1 |
| Bottle, joint | 50.19 / 50.27 | 66 / 71 | 4 / 5 | 50.41 / 50.54 | 80 / 80 | 1 / 1 |
| Bottle, shuffled | 40.80 / 4.57 | 91 / 132 | 0 / 6 | 21.45 / 0.00 | 116 / 142 | 0 / 0 |
| Box, separate | 63.63 / 63.67 | 29 / 31 | 4 / 5 | 62.83 / 64.06 | 36 / 38 | 0 / 0 |
| Box, joint | 65.24 / 61.67 | 23 / 21 | 7 / 13 | 66.55 / 66.57 | 32 / 32 | 0 / 2 |
| Box, shuffled | 47.50 / 49.93 | 43 / 41 | 8 / 12 | 45.95 / 54.45 | 56 / 46 | 0 / 0 |

With the margin, joint training helped logical box localization in both runs. The bottle scores were similar. Even shuffled targets produced some warnings because validation still provides location-specific limits. Each layout supplies its own masks, background class and calibration. This comparison does not establish transfer to an unseen category.

## What happens when one ingredient disappears?

On logical boxes 003 through 013 the material check missed all eleven substitutions. The compartment can remain full when a component disappears. We trained a network inside each learned region to separate six recurring patch appearances. Each fit uses the same 2,048 sampled interior locations across photos. We encourage confident assignments and similar overall frequencies across the six groups. The balanced variant adds a penalty for unequal group frequencies within each healthy photo.

A shortage means a group's share fell below half its smallest healthy share across training and validation. We ignore groups whose minimum is at most 0.0001. The stricter comparison also requires a group above its largest healthy share. Only photos with no prior material warning can change.

| Isolated box comparison | Logical Dice (%) | Mean logical Dice (%) | Logical misses of 83 | Healthy alarms of 102 | Structural Dice (%) |
|---|---:|---:|---:|---:|---:|
| Material check | 72.03 / 72.40 | 58.63 / 58.96 | 17 / 17 | 1 / 1 | 51.12 / 52.19 |
| Shortage | 73.88 / 73.61 | 69.00 / 68.56 | 6 / 7 | 5 / 6 | 44.40 / 45.20 |
| Shortage and surplus | 73.64 / 72.66 | 62.55 / 61.95 | 13 / 14 | 1 / 3 | 49.67 / 47.77 |
| Balanced shortage | 72.90 / 75.34 | 66.50 / 68.49 | 9 / 7 | 5 / 2 | 46.77 / 50.62 |
| Balanced shortage and surplus | 74.02 / 74.74 | 64.53 / 65.53 | 11 / 10 | 2 / 1 | 50.39 / 52.19 |

The shortage check recovered 11 and 10 substitutions but added four and five healthy alarms. Balanced training with a surplus requirement recovered six and seven with only one and zero additional alarms. Earlier probes compared three, six and twelve groups and full versus interior masks. The choice of six groups and interior sampling reflects development feedback. This experiment runs separately from the five-product scores.

## Integrated five-product results

The full run reproduced all 675 printed control metric rows from the preceding experiment. Only bottles and boxes activated the region checks. All options retain the previous prediction when the added checks are silent. Variant agreement is the first addition. The earlier region comparison then uses template tracking for labels and a statistical comparison of material appearance inside the learned compartments. The three classifier alternatives replace these region decisions while retaining variant agreement. The supplement uses the margin classifier only when the earlier region check is silent.

| Method | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Logical misses of 561 | Physical misses of 432 | Healthy alarms of 575 |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 75.66 / 76.10 | 35.09 / 31.93 | 71.79 / 71.50 | 102 / 99 | 275 / 273 | 33 / 34 |
| Variant agreement | 75.96 / 76.65 | 34.21 / 32.71 | 71.43 / 71.67 | 75 / 72 | 264 / 267 | 33 / 34 |
| Earlier region checks | 79.77 / 80.05 | 41.67 / 41.91 | 74.52 / 74.56 | 53 / 50 | 248 / 248 | 34 / 35 |
| Minimum | 77.32 / 77.53 | 39.39 / 38.96 | 71.89 / 71.66 | 64 / 58 | 247 / 245 | 40 / 43 |
| Margin | 77.87 / 78.42 | 46.76 / 47.35 | 73.87 / 74.16 | 69 / 64 | 256 / 257 | 33 / 35 |
| Half | 78.45 / 79.00 | 43.43 / 43.28 | 74.43 / 74.68 | 72 / 69 | 260 / 262 | 33 / 34 |
| Supplement | 79.68 / 80.0047 | 40.94 / 41.12 | 74.21 / 74.30 | 53 / 48 | 246 / 246 | 34 / 36 |

The earlier region checks gave the highest pooled logical Dice. Their mean logical Dice per photo was 68.36% and 68.46%. Bottle logical Dice reached 72.23% and 72.24%, with 13 complete misses in both runs. Box logical Dice reached 71.52% and 72.19%, with 17 complete misses in both. The five-product aggregate in the second run exceeds 80%, but bottles, boxes and bags remain below 80% individually. The margin classifier increased pooled structural Dice while missing more physical defects. These results remain retrospective, and the original hybrid benchmark is unchanged.
