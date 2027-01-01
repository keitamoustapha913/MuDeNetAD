# Why did good bags trigger the shared neighborhood network?

The [center exchange study](TEXTURE_RELATION.md) showed that a model can distinguish intact and exchanged patches yet frequently flag an intact photograph. A training image contributes 512 randomly chosen neighborhoods. The alarm uses the maximum over more than 30,000 positions on each screw bag. Random sampling may omit a small but recurring region that dominates the alarm.

The [diagnostic](relation_shift.py) records the maximum smoothed combined score, its position and its three neighborhood descriptors for each good photograph. The [summary](relation_shift_report.py) checks the original validation cutoff and the number of healthy test alarms at both neural seeds. The training distribution includes the images used to fit the model. Its maxima are diagnostic and do not provide independent validation.

## A controlled training comparison

We [select](relation_mining.py) 32 good training images per collection, with a different draw from the original training run. These images may overlap the original draw. For each network, the eight highest scoring local peaks provide additional examples of intact neighborhoods. A control draws the same number of random sites from those same images. We copy the fitted weights, restart the optimizer and train both copies for 200 more steps using identical minibatch indices. Each step retains 512 intact and 512 exchanged examples and adds 64 intact examples from the corresponding collection of extra patches.

The [comparison](relation_mining_check.py) recalibrates every variant on each product's normal validation images. It verifies the original combined models' cutoffs, healthy alarms and correctly placed peaks against the earlier results. The same 18 defective and 575 healthy photographs with empty predictions in either inspector run enter evaluation. Neither baseline detector changes.

## Reproduction

Use the ordered [product roots](LIVE_INVENTORY.md). The last argument of the first command selects which collection to inspect after fitting on all five.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m relation_shift "${roots[@]}" 2 > .artifacts/five/bag-shift.txt
python -B -m relation_shift_report .artifacts/five/bag-shift.txt | cmp - relation_shift_results.txt
python -B -m relation_mining_check "${roots[@]}" | cmp - relation_mining_results.txt
python -B -m relation_mining_validation "${roots[@]}" | cmp - relation_mining_validation.txt
python -B -m texture_candidates_report relation_mining_results.txt
python -B -m unittest tests.test_relation_mining tests.test_texture_relation tests.test_texture_candidates
```

## Where the score distribution changed

The [normal response summary](relation_shift_results.txt) shows a gap between the 60 validation photographs and both other healthy splits. The table counts photographs whose single strongest response fell in the last of 16 equal horizontal position bins. Each bin spans 40 columns on the 640-pixel-wide inspection grid. We noticed this area after examining the scores. It is only a diagnostic.

| Healthy split | Rightmost bin at seeds 42 / 7 | Above validation maximum anywhere | Largest score |
|---|---:|---:|---:|
| Training, 360 | 119 / 113 | 64 / 71 | 17.52 / 15.25 |
| Validation, 60 | 0 / 0 | 0 / 0 | 9.23 / 8.47 |
| Test, 122 | 56 / 54 | 43 / 41 | 16.01 / 13.99 |

All 43 and 41 false alarms had their largest response in that rightmost bin. The measurements establish that the calibration sample missed a recurring normal high response. They do not identify what physical feature produced it. Using the largest training response as an additional cutoff would suppress every one of these alarms, but the original detector already failed to accept a correct peak on any of the 18 damaged photos. Raising the global cutoff cannot help those cases.

## What changed on real products?

The [saved comparison](relation_mining_results.txt) includes the original score and both updates. Each pair reports seeds 42 and 7. A candidate counts if its center lies inside an annotated defect before applying the alarm cutoff. At most eight candidates per model and image are considered.

| Model | Healthy bag alarms out of 122 | All healthy alarms out of 575 | Damaged photos with a correct candidate out of 18 |
|---|---:|---:|---:|
| Original | 43 / 41 | 53 / 51 | 3 / 5 |
| Extra random patches | 42 / 44 | 49 / 53 | 3 / 5 |
| Extra high-scoring patches | 2 / 0 | 5 / 12 | 1 / 0 |

Neither update put a candidate above threshold inside any of the missed defects. The difficult examples reduced healthy alerts in both runs, but also suppressed useful candidates such as connector 044. A decrease in false alarms alone does not justify adding this model to the inspector.

## Sensitivity to simulated changes

The [independent refit](relation_mining_validation.py) repeated the intact versus exchanged comparison on 305 normal validation photos. All original rankings matched. The [updated rankings](relation_mining_validation.txt) show how often an exchanged center received a higher score than its intact counterpart, with half credit for ties.

| Product | Random extra examples | High-scoring extra examples |
|---|---:|---:|
| Bottles | 86.29 / 87.52 | 82.55 / 84.26 |
| Breakfast boxes | 94.49 / 94.71 | 92.96 / 93.09 |
| Screw bags | 90.26 / 91.07 | 87.32 / 88.92 |
| Pushpins | 82.27 / 84.09 | 79.26 / 82.39 |
| Connectors | 68.22 / 68.12 | 67.69 / 66.93 |

The high-scoring examples reduced ranking accuracy relative to random extra practice in all ten comparisons. This supports a loss of sensitivity beyond the change in calibration alone.
