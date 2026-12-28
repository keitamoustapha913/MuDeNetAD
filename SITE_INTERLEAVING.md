# When do two materials share one defect?

The [texture check](SITE_TILE_TEXTURE.md) narrowed small warnings. On several large breakfast-box defects it still highlighted only one side of a mixture. In a healthy box the pieces move, but most pieces of one material stay on one side of the other material. A substitution can remove an ingredient altogether. A mixture leaves recognizable patches of both materials in the wrong order.

## Measuring order

Find touching regions in the learned material map. Only one pair qualified across the five collections. The line between the two learned centers supplies a direction. Project the interior patches onto that line. Count how often a patch of the first material falls beyond a patch of the second in the wrong direction. Ties do not count. Divide by the square of the number of interior patches so that a few isolated wrong predictions carry little weight.

The existing neural classifier supplies the material probabilities. We compare votes over 50% and over 99% confidence. For each cutoff, take the largest reversed-pair fraction on 62 healthy validation boxes. The two maxima were 0.003824 and 0.000366 in the first run, 0.004372 and 0.000262 in the second.

If a previous warning covers exactly one member in full, the final check extends it to both when the high-confidence fraction exceeds the midpoint of the two maxima. Pixels outside the pair stay untouched. We selected this compromise after seeing benchmark results. The confidence levels, order statistic and rule for expanding a warning are engineered.

## Breakfast-box comparison

Pairs show seeds 42 and 7. The first two comparisons use the matching validation maximum. The strict comparison uses the larger maximum for high-confidence votes.

| Rule | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Previous | 83.87 / 82.85 | 60.53 / 62.58 | 78.50 / 78.23 |
| Majority votes | 83.35 / 82.85 | 65.39 / 65.36 | 78.95 / 78.35 |
| High confidence | 83.41 / 82.37 | 66.15 / 67.86 | 79.28 / 78.92 |
| Strict | 83.87 / 82.85 | 68.23 / 68.66 | 80.32 / 79.63 |
| Midpoint | 83.87 / 82.85 | 68.23 / 70.22 | 80.32 / 80.02 |

Only physical photos 076 and 078 through 081 changed under the midpoint rule. All five improved in both runs. Four reached 94.03–94.47% Dice. On 076 the detector kept an unrelated warning and achieved 70.25%. Mean Dice per damaged box reached 31.39% and 31.45%. Complete physical misses remained at 42 and 44 of 90.

## Standalone pooled Dice

| Product | Logical (%) | Combined (%) | Structural (%) |
|---|---:|---:|---:|
| Juice bottle | 83.32 / 83.46 | 81.90 / 81.96 | 72.66 / 72.95 |
| Breakfast box | 83.87 / 82.85 | 80.32 / 80.02 | 68.23 / 70.22 |
| Screw bag | 93.22 / 92.89 | 91.27 / 90.65 | 12.97 / 12.14 |
| Pushpins | 91.97 / 91.98 | 91.27 / 91.28 | 43.56 / 43.63 |
| Splicing connectors | 92.83 / 92.80 | 89.88 / 89.76 | 41.24 / 40.73 |
| All | 89.53 / 89.24 | 86.67 / 86.44 | 61.82 / 61.93 |

All five products exceeded 80% pooled logical and combined Dice. None exceeded 85% structural Dice. The breakfast-box combined result is fragile. Removing one photo at a time brought it down to 80% or below in 3 and 51 of 275 trials. The worst scores were 79.85% and 79.53%. Mean per-defect combined Dice on boxes was only 53.29% and 52.76%. Blind evaluation remains necessary.

## Verification

We replayed the previous 275 box masks per run. Direct enumeration of reversed pairs reproduced all four decisions for the 53 and 50 eligible images. All other masks passed through unchanged. We retained the earlier counts for the other four products. To run from the beginning use the following commands.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --interleaving
python -m unittest tests.test_site_interleaving
```
