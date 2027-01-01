# When two length estimates disagree with a healthy bag

The [length experiment](SHARED_RESIDUAL_LENGTHS.md) found part of 106 logical defects in one run and only 72 in the other, out of 137 screw bags. Both runs learned the same two typical lengths. Why did the second run miss so many more cases?

## A misleading healthy example

The detector uses the strongest apparent duplicate in healthy photos as the warning threshold. In the weaker run, the largest score was 0.935 and the runner-up was 0.720. Looking at the first photo revealed that the fitted strip for the shorter part extended across its neighbor. The two strips shared about 15% of the smaller strip's area. The weaker of their two template correlations was only 0.659. One poorly aligned pair therefore set a high threshold for every test bag.

We tested two explanations. The network could be learning incorrect size labels from these healthy examples. It could also be too confident in the placement supplied by the template search.

## Can we learn from a pair without assigning both labels?

The [label experiment](normal_parts/shared_residual_labels.py) uses 96 healthy training bags and 60 healthy validation bags. Templates assign tentative short or long labels. On healthy bags where both labels are the same, we try giving each label a quarter of its usual weight or dropping the labels entirely. We normalize weights to preserve the average scale of the classification loss. Every pair still contributes to the penalty for predicting anything other than one of each size. Validation affects the cutoff and eligibility only.

We also score a proposed duplicate by multiplying neural confidence by the weaker of its two template correlations. This asks how well both proposed parts fit. Each control calibrates its own maximum on healthy observations. The confirmation rule preserves the original warnings and adds a warning only when both the correlation-weighted score and the network trained without conflicting labels exceed their own cutoffs.

## Can both proposed parts occupy that space?

The [overlap experiment](normal_parts/shared_residual_overlap.py) tests a distinct explanation using the original network. It represents the two matches as rotated strips using the two learned lengths and the existing six-cell endpoint width. If a fraction of the smaller strip overlaps the other, reduce neural confidence by that fraction. Calibrate on healthy examples again. Overlap is possible in real bags, so the penalty is gradual.

The agreement rule keeps all original warnings. To add a warning it requires both the correlation-weighted score and the overlap-adjusted score to exceed their healthy maxima. These checks use the same neural predictions. Their errors can be correlated. Existing masks stay intact. The method can only add the two disputed endpoint regions on a previously silent photo.

## Results on screw bags

Each pair shows seeds 42 and 7 on the same photos. A hit means at least one predicted pixel overlaps the defect. Mean logical Dice gives each of the 137 logically defective photos equal weight, including misses. Healthy alarms count photos among 122 healthy test bags.

| Decision | Logical hits | Mean logical Dice | Pooled logical Dice | Healthy alarms |
|---|---:|---:|---:|---:|
| Original network | 106 / 72 | 62.247 / 45.562% | 90.271 / 88.975% | 1 / 0 |
| Quarter weight for conflicting labels | 106 / 90 | 62.247 / 53.738% | 90.252 / 89.119% | 2 / 0 |
| Drop conflicting labels | 105 / 87 | 61.829 / 52.328% | 90.266 / 89.089% | 1 / 0 |
| Template correlation alone with a healthy cutoff | 63 / 61 | 41.448 / 39.992% | 89.857 / 88.828% | 1 / 1 |
| Correlation-weighted network | 106 / 104 | 62.247 / 59.616% | 90.253 / 89.216% | 2 / 0 |
| Confirmation by network trained without conflicting labels | 106 / 88 | 62.247 / 53.088% | 90.271 / 89.114% | 1 / 0 |
| Overlap-adjusted network | 106 / 106 | 62.247 / 61.488% | 90.271 / 89.285% | 1 / 0 |
| Agreement of appearance and overlap checks | 106 / 101 | 62.247 / 58.991% | 90.271 / 89.239% | 1 / 0 |

## Which correction helped?

The largest improvement came from addressing the fit of each part. In seed 7, the overlap adjustment alone produced the highest pooled logical and combined Dice among the calibrated alternatives. The two runs reached the same logical hit count. That does not establish that they found the same photos. One more physical defect received some overlap in seed 7, but structural Dice slipped from 2.157% to 2.126%.

Requiring agreement preserved the earlier structural results and healthy alarm counts. It recovered 29 previously missed logical photos in seed 7 and left seed 42 unchanged. Of those 29, 22 scored above 50% Dice and 7 above 80%. Median Dice among the recovered photos was 74.48%. The separate label confirmation recovered 16, of which 12 exceeded 50% and 3 exceeded 80%.

| Method | Structural Dice | Structural hits of 82 | Combined Dice |
|---|---:|---:|---:|
| Original | 1.637 / 2.157% | 4 / 3 | 87.545 / 87.142% |
| Overlap-adjusted | 1.637 / 2.126% | 4 / 4 | 87.545 / 87.423% |
| Agreement | 1.637 / 2.157% | 4 / 3 | 87.545 / 87.411% |

**The standalone model still misses almost all physical damage.** It also assumes two length groups, a fixed strip width and engineered rules for combining scores. Even the overlap correction leaves 31 logical misses per run. A useful next test is whether the model can infer how many pieces remain visible before committing to just two proposals. Several missed photos contain three elongated parts.

We used the same eligibility checks across five collections. Only screw bags qualified. No scores for the main five-product inspector changed. Healthy photos supplied all model training and calibration data. Inspection of benchmark results and failures influenced the choice of controls and rules. These are retrospective comparisons across two seeds.

## Reproduction

The [label report](shared_residual_labels_results.txt) calls the correlation-weighted network complete and the two-network check confirmed. The [overlap report](shared_residual_overlap_results.txt) calls the same correlation weighting appearance. Separate uses overlap alone and agreement combines both checks while preserving original warnings. Both reports compare the original length results against their archive.

Each score row gives collection, seed, compact count, method, logical Dice and hits, structural Dice and hits, combined Dice, healthy alarms and mean logical Dice per photo. The console also reports the number of newly recovered logical photos, how many exceeded 50% and 80% Dice, and their median Dice. A run with no recoveries has no median.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for action in verify overlap-verify; do
  python -B -m normal_parts.shared_residual_labels_report "$action" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
python -B -m unittest tests.test_shared_residual_labels tests.test_shared_residual_overlap
```
