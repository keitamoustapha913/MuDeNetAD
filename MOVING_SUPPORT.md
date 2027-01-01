# Which pair conflicts look like healthy parts?

In both [paired fits](MOVING_PAIR.md) healthy validation bag 042 set the largest conflict score, 7.26 and 5.88. A single global cutoff discarded 16 and 18 logical overlaps. A lower cutoff can admit ordinary reflections or damaged parts into an inventory warning. We tested whether familiarity with healthy crops provides extra evidence.

For each learned role, save the network features before its last layer from training pairs assigned opposite roles. Compare each new crop with its five nearest training examples of the predicted role. Divide the original conflict score by the larger of the two mean distances plus a small numerical safeguard. This favors pairs where both crops resemble familiar examples.

The optional review accepts either the original score or this adjusted score above its own maximum across 60 healthy validation photos. Fit SupportedPair on prepare_pairs output, call calibrate on the healthy validation images, then call refine with an image and the existing mask. Only empty masks can change.

## Results on 341 screw bags

Numbers give seeds 42 and 7. Overlap counts logical defects with any correctly localized pixel among 137. Alarms count healthy photos among 122. Dice scores are percentages.

| Review | Overlap | Alarms | Mean logical | Pooled logical | Structural | Combined |
|---|---:|---:|---:|---:|---:|---:|
| Original | 89 / 90 | 0 / 0 | 53.23 / 53.65 | 84.30 / 84.30 | 5.13 / 5.55 | 83.34 / 83.35 |
| Separate role limits | 92 / 95 | 2 / 2 | 54.30 / 55.07 | 84.26 / 84.28 | 4.81 / 5.00 | 83.24 / 83.22 |
| Adjusted score alone | 88 / 90 | 0 / 0 | 52.40 / 53.36 | 84.34 / 84.34 | 5.13 / 5.55 | 83.38 / 83.38 |
| Either score | 90 / 92 | 0 / 0 | 53.27 / 54.21 | 84.33 / 84.35 | 5.13 / 5.55 | 83.37 / 83.39 |

Replacing learned features with raw grayscale distances added no logical overlap to the original decisions. Comparing relative distances to the two roles multiplied by the original score recovered two and three overlaps but reduced structural Dice to 4.96% and 5.36%. The choice of combined scores followed these comparisons. The small gain on familiar photos needs independent verification. This standalone model still has weak physical localization and assumes complementary roles. The full five-product system is unchanged.

## Reproduction

The runner refits both networks and checks raw scores for all archived nonempty pair proposals. The same candidate masks supply pixel counts. Each integer in the results stores one decision bit per entry in METHODS, starting at the least significant bit. The report checks proposal coverage, raw decisions and validation alarms.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m moving_support_check .artifacts/cross/screw_bag | cmp - moving_support_results.txt
python -B -m moving_support_report
python -B -m unittest tests.test_moving_support
```
