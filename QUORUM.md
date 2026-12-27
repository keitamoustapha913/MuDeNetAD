# How sensitive are the surface alarms to the training seed?

The [nearest-normal check](EXEMPLAR.md) found different damaged connectors in its two runs. Before examining the new seeds, define the following comparisons on the same saved upstream predictions.

* Use seed 42 with 13 on upstream run A and seed 7 with 31 on upstream run B. Within each pair, score the two scans from each start and take the strongest eligible normalized neural distance. Keep the existing 50% grid overlap requirement. A region can be selected by one start. The two starts do not have to agree.
* Compare the original 1.4 margin with a margin estimated solely from normal validation images. In each product, seed and scan, hold out one good photograph at a time. Normalize the held-out proposals using the maximum neural mean and maximum neural peak of the other photos. Use the largest eligible ratio over every holdout, all products and the starts in the comparison, with a floor of one. At prediction use the full normal validation reference and a strict greater-than test.
* Report single-start controls on the same upstream predictions. Count complete structural misses, alarms on good photos, mean and pooled structural Dice and all original pooled targets. Keep the old detector if the new approach adds false alarms or loses detections in either run.

This is a new-seed comparison on an already reviewed benchmark. It cannot establish transfer to unseen data. Only the proposed margin is estimated from good images. The agreement rule and earlier stages retain benchmark-informed choices.

## Which misses are common to both original runs?

A complete miss means zero intersection with a marked physical defect. A single overlapping pixel removes a photo from this count. The comparison uses the same 432 physically defective photos in both runs.

| Product | Missed in both | Only A | Only B |
|---|---:|---:|---:|
| Breakfast box | 27 | 1 | 2 |
| Splicing connectors | 6 | 1 | 2 |
| Pushpins | 1 | 0 | 0 |
| Screw bag | 7 | 0 | 0 |
| Juice bottle | 4 | 1 | 0 |
| Total | 45 | 3 | 4 |

The two runs differ on seven physical misses. Even a perfect selector restricted to the two final outputs would still miss 45 photos. This diagnostic uses annotations to measure overlap after predictions are fixed.

## Reproduce

From the repository root in the vision environment, the first two Python commands use saved scores. The last two regenerate the additional seeds and rebuild their archive. The old upstream maps remain fixed, so the intervention measures only the final surface comparison.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.quorum_results
python -m unittest tests.test_quorum
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
folder=$(mktemp -d)
python -m normal_parts.exemplar_check --partners "$folder" "${roots[@]}"
python -m normal_parts.quorum_results "$folder"
```

## Results of the original comparison

Each pair shows A / B. Miss counts cover 432 physically defective photos. False alarms cover 575 good photos. The comparison plan was committed as `8aed7b2` before scoring the additional starts.

| Starts | Decision margin | Complete misses | Good alarms | Mean structural Dice | Pooled targets |
|---|---|---:|---:|---:|---:|
| Original | Fixed 1.4 | 48 / 49 | 2 / 2 | 69.41 / 68.75% | 15 / 15 |
| Original | Holdout maximum | 48 / 48 | 3 / 2 | 69.41 / 68.83% | 15 / 15 |
| Additional only | Fixed 1.4 | 49 / 50 | 2 / 4 | 69.33 / 68.61% | 15 / 15 |
| Additional only | Holdout maximum | 49 / 50 | 2 / 10 | 69.33 / 68.61% | 15 / 14 |
| Paired | Fixed 1.4 | 48 / 49 | 2 / 4 | 69.41 / 68.75% | 15 / 15 |
| Paired | Holdout maximum | 49 / 48 | 2 / 5 | 69.33 / 68.83% | 15 / 15 |

Neither paired strategy met the acceptance rule. A second start sometimes introduced a high response on a good photo. The additional seed 13 also pushed the estimated margin to 1.49972, enough to suppress the earlier recovery in A.

## Exploratory correction after reviewing results

The initial margin estimator uses only proposals with 50% overlap between scans when measuring the largest held-out response. This leaves few extreme cases for estimating how much scores fluctuate. For the original seed 42 the margin fell to 1.21331 and raised a new alarm on good connector 005.

We kept the holdout maximum as a lower bound. For each scan, product and neural distance summary, take each good validation photo's largest value across all proposals, including those without a corroborating scan. Divide the highest photo maximum by the second highest. These 20 ratios describe how much the extreme scores vary. Compute the upper quartile plus 1.5 times the interquartile range and cap it at the largest observed ratio. Use the larger of that estimate and the holdout bound. This additional safeguard can raise a low margin. It cannot reduce an overly conservative holdout maximum.

| Starts | Margin A / B | Complete misses | Good alarms | Pooled targets |
|---|---|---:|---:|---:|
| Original | 1.40322 / 1.30472 | 48 / 48 | 2 / 2 | 15 / 15 |
| Additional only | 1.49972 / 1.21515 | 49 / 50 | 2 / 8 | 15 / 15 |
| Paired | 1.49972 / 1.30472 | 49 / 48 | 2 / 5 | 15 / 15 |

The experimental audit now uses the original starts with this safeguard. Its numerical margin is computed entirely from good validation images. Choosing this rule and retaining the original starts followed benchmark review, so this is a retrospective improvement. The added starts show that the alarm remains sensitive to initialization.

A retained every previous prediction. B changed only connector 012, reaching 331 of 1,272 marked pixels with 536 predicted pixels, or 36.62% Dice. Mean physical Dice on connectors rose from 68.29% to 68.72% in B. Both runs now have 48 complete physical misses, with 44 in common. Four cases differ in each direction. The same number of misses does not mean the same products were missed.

For live use, `quorum.learn` accepts a mapping to pairs of sampled training images and normal validation images. Supply every fourth normal training image in sorted order. It returns per-product models and one shared margin. Use `quorum.predict` with that product's models and the prediction immediately before the nearest-normal step. The previous fixed-margin step is replaced.

Fresh connector fits with the saved all-product calibration reproduced the selected overlaps and areas for A on 045 and for B on 012 and 013. Every nonempty upstream prediction retains priority.
