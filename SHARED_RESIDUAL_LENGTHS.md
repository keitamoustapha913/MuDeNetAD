# Which end of the part is wrong?

A bag can contain two screws and still have the wrong contents. If both are long, the inspector needs to show which part of each screw would change if it were replaced by a short one. Either screw could be the replacement. Highlighting the difference on both candidates expresses that ambiguity.

The [previous standalone model](SHARED_RESIDUAL_SETS.md) measured how much texture was left after accounting for compact parts. That helped find missing material but could miss two pieces of the same size. This experiment addresses substitutions on photos where the previous model stayed silent. It cannot retract a previous whole-bag alarm.

## Learn from the easiest examples first

1. On 96 healthy training photos, find isolated elongated patches in the residual network's map. Align their more textured ends and look for two recurring lengths. Take a median grayscale crop around each length. These are the two reference patterns.
2. Rotate the image in five-degree steps. Search for both patterns in both directions. Keep up to two matches with different center lines supported by the residual map. This lets two touching pieces produce distinct matches even when they share one outline.
3. Check how often one of each length appears. Require at least 70% agreement in training and separately in healthy validation. Only screw bags passed the earlier compact inventory checks across the five collections.
4. For each match, read brightness and residual scores along its axis, using both a narrow and a wide strip. Average network predictions before the sigmoid across the two reading directions. Train on the tentative length labels, penalizing deviations from one expected long part per healthy pair.
5. When both templates suggest the same length, take the weaker of the two neural confidence scores for that length. Require it to exceed every such healthy score across training and validation. Draw two small rectangles near the less textured ends. Their length equals the difference between the two learned lengths.

The [earlier length study](SHARED_LENGTHS.md) also tested two sizes. It measured separate contours after subtracting the background. This version searches for individual patterns within a shared texture region and uses a different compact detector. Their absolute scores cannot isolate the effect of this change.

## Controls

All options keep existing alarms. Templates accepts two matches of the same size without a network review. Independent trains a classifier on the tentative labels alone. Complete adds the pair penalty. Each network uses its own healthy cutoff. The evaluation loads test masks after prediction and checks that the prior reproduces the previous pooled scores and counts.

## Results on screw bags

Both runs learned lengths of 32 and 46 cells on a 160 by 110 map. The initial template matches contained one of each in 83 and 79 of 96 training photos and 47 and 44 of 60 validation photos. Entries below show seeds 42 and 7. A hit requires just one correctly highlighted pixel. The mean gives equal weight to all 137 logically defective photos, including misses.

| Method | Logical hits | Mean logical Dice | Pooled logical Dice | Structural Dice | Combined Dice | Healthy alarms of 122 |
|---|---:|---:|---:|---:|---:|---:|
| Prior | 60 / 58 | 39.702 / 38.425% | 89.837 / 88.817% | 1.143 / 1.241% | 87.118 / 86.979% | 0 / 0 |
| Templates | 114 / 118 | 63.227 / 63.694% | 89.739 / 88.651% | 1.911 / 2.094% | 86.772 / 86.418% | 28 / 33 |
| Independent | 66 / 67 | 42.264 / 43.046% | 89.874 / 88.838% | 1.637 / 2.543% | 87.139 / 87.000% | 1 / 4 |
| Complete | 106 / 72 | 62.247 / 45.562% | 90.271 / 88.975% | 1.637 / 2.157% | 87.545 / 87.142% | 1 / 0 |

Adding the pair penalty to independent classification recovered 40 and 5 more logical hits with equal or fewer healthy alarms. Compared with templates alone, the complete model avoided 27 and 33 healthy alarms but lost 8 and 46 logical hits. The second run gives up much more coverage. Neither run supports choosing a model based on pooled Dice alone.

The complete check touched just 4 and 3 of 82 physical defects. Physical damage requires a separate local appearance signal. This standalone study leaves the main five-product inspector unchanged.

## Why do the runs differ?

The [sensitivity check](normal_parts/shared_residual_sensitivity.py) fixes the compact detector at seed 42. It varies the residual network and pair classifier independently on healthy photos. The last two columns measure the strongest apparent duplicate and the runner-up. The strongest sets the alarm cutoff. The scores are specific to their trained classifier.

| Residual seed | Classifier seed | Training pairs of 96 | Validation pairs of 60 | Eligible | Highest | Second |
|---|---|---:|---:|---|---:|---:|
| 42 | 42 | 83 | 47 | Yes | 0.608 | 0.577 |
| 42 | 7 | 83 | 47 | Yes | 0.741 | 0.719 |
| 7 | 42 | 72 | 36 | No | 0.772 | 0.544 |
| 7 | 7 | 72 | 36 | No | 0.815 | 0.597 |

Changing the residual network alone dropped validation agreement from 47 to 36 pairs, below the required 42. For diagnosis the audit computes scores even for rejected configurations. The main evaluation changes the compact detector seed too, which explains why its second run has a different input and passes eligibility. These results establish sensitivity before classification. They do not fully explain the difference in test hits.

A useful next experiment would measure whether the same pieces are recovered across multiple healthy training runs before accepting their labels. The current two-size hypothesis, shape filters, cutoff rule and endpoint width are engineered. Test errors informed development. A blind evaluation is still needed.

## Reproduction

The [report](shared_residual_lengths_results.txt) starts each row with collection, seed and compact candidate count. Length rows give the two modes and training and validation agreement counts. Method rows give pooled logical Dice and hits, pooled structural Dice and hits, combined Dice, healthy alarms and mean logical Dice per photo. Dice values are percentages.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m normal_parts.shared_residual_lengths_report verify \
  ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
  .artifacts/five/pushpins .artifacts/five/splicing_connectors
python -B -m normal_parts.shared_residual_sensitivity .artifacts/cross/screw_bag
python -B -m unittest tests.test_shared_residual_lengths
```
