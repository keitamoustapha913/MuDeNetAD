# Does a larger photo help the network find damage?

The [previous network](SHARED_DENSE_TRANSFER.md) could often point to artificial damage in a small patch. In a whole photo it rarely pointed to real damage. We tested two possible causes. Does shrinking the photo hide the damage? Can we suppress distractions by comparing each location with healthy examples?

**Increasing resolution helped the network point to damage in both runs.** At the largest size its strongest warning still landed outside the damage in 374 and 395 of 432 photos. The problem persists before applying any alarm threshold. We kept the main inspector unchanged.

## Looking at the same photos at four sizes

Each pair shows seeds 42 and 7. A peak means the highest scoring point landed on the annotated damage. A hit means the final outline overlapped the damage by at least one pixel. Healthy alarms count photos out of 575. All 432 damaged photos show physical defects. Logical defects are excluded.

| View | Network peaks | Network hits | Healthy alarms | Early feature peaks | Early feature hits | Healthy alarms |
|---|---:|---:|---:|---:|---:|---:|
| Original 160 × 128 control | 20 / 16 | 5 / 1 | 4 / 9 | 68 / 64 | 13 / 21 | 13 / 21 |
| Long edge 160 | 27 / 15 | 2 / 2 | 12 / 8 | 51 / 54 | 11 / 12 | 5 / 17 |
| Long edge 320 | 24 / 24 | 13 / 1 | 9 / 18 | 56 / 44 | 15 / 7 | 14 / 11 |
| Long edge 640 | 58 / 37 | 8 / 4 | 13 / 23 | 55 / 53 | 8 / 13 | 2 / 11 |

The last three views preserve the photo's proportions. The [full results](shared_dense_scale.txt) include four ways of scoring each location. We used the same adapted weights at every size. Each network first trained on simulated damage on four products, then practiced on synthetic changes to healthy examples of the fifth.

- **Raw** uses the network's final score.
- **Center** measures how far that score is above its usual value at that location.
- **Early** compares the 16 signals after two convolutional layers with their healthy values.
- **Late** repeats that comparison after four layers.

We estimated averages and variances from the first 96 healthy training photos per product. We added 10% of each channel's spatially averaged variance and a floor of 0.000001 before standardizing. For early and late signals we took the root mean square across channels and smoothed over a 3 × 3 neighborhood. Each method requires a score above the highest healthy validation score or zero, whichever is larger. Connected regions grow down to half that cutoff for reference comparisons and down to zero for raw scores.

## Does the network add information beyond color?

At a long edge of 320 we compared early signals with the three color channels sampled every two pixels. The joint comparisons account for which signals normally change together at the same location. They use the same variance adjustment on the covariance diagonal. Color uses no random training, so its repeated values reflect the same calculation.

| Signals | Peaks | Hits | Healthy alarms |
|---|---:|---:|---:|
| Color | 82 / 82 | 8 / 8 | 8 / 8 |
| Color together | 91 / 91 | 10 / 10 | 14 / 14 |
| Early network | 56 / 44 | 15 / 7 | 14 / 11 |
| Early network together | 56 / 51 | 12 / 4 | 16 / 8 |

[Color comparisons](shared_dense_covariance.txt) pointed to damage more often than early network signals. That advantage did not consistently translate into better outlines. Even the strongest color comparison pointed outside the defect on 341 photos. A useful next test would compare the same features after aligning individual parts, since an image location can contain a different object in each healthy photo.

## Reproduction

Run from the repository root in the project environment. Both commands repeat training. The recorded experiments reused the same adapted weights for both comparisons.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -m normal_parts.shared_dense_scale "${roots[@]}" > scale.txt
python -m normal_parts.shared_dense_covariance "${roots[@]}" > covariance.txt
diff -u shared_dense_scale.txt scale.txt
diff -u shared_dense_covariance.txt covariance.txt
```

All ten raw control rows matched the previous adapted results. All ten early network rows at 320 matched across the two calculations at reported precision. These checks use the same benchmark that guided development. They do not establish performance on new products.
