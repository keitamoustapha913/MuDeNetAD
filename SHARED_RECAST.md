# Recovering added objects when only part of the object stands out

The [width profile study](SHARED_FLARES.md) left 6,230 / 4,672 incorrectly marked or missed pixels on pushpin damage photos 045 through 064. Two problems appeared repeatedly. A thin healthy tip could get a higher insertion score than a foreign object. An added component with a different color could have its body highlighted while its metal extension was left out.

## Recover a broad warning

We reuse the [insertion network](SHARED_ADDITIONS.md). For images with at most 20 marked pixels we rank learned regions by the sum of predicted probabilities. We take the first proposal leaving at least 70% of a typical colored body outside its proposed mask. This helps exclude a normal pin mistaken for an addition.

Ranking alone still produced high scores on metal tips and compartment edges. We now take the lowest probability in each seven-by-seven neighborhood and sum these values over the interior, excluding a 10% margin. A narrow line has little support across that neighborhood. The score must exceed the maximum across the 96 healthy training images and all healthy validation images. We add the original region above 25% probability to the existing warning. The neighborhood test decides whether to trust the proposal and leaves its fine outline intact.

## Recognize the same shape in a different color

For larger warnings, we check whether the most affected compartment still contains enough colored material outside the warning to account for at least 65% of a typical body. We compare the dominant color of the warning with the background and with the usual foreground color learned from healthy photos. A similar color or a weak contrast stops the check.

We match the selected material against rotated copies of the learned silhouette. Shape overlap and the brightness and color along the expected extension jointly select an orientation. After requiring evidence for both body and extension, we combine the fitted body with nearby pixels of a similar color. A local search over offsets and slopes follows the visible extension.

This uses healthy reference shapes and an existing neural network. It adds engineered decision rules and uses the earlier brightness and color assumptions for metal extensions. The replacement can lose a separate defect. We inspected benchmark errors during development, so these results are retrospective.

## Pushpin results

Pairs show seeds 42 and 7. Each comparison starts with the same earlier predictions.

| Method | Logical Dice | Structural Dice | Combined Dice | Damage hits out of 81 | Mean damage Dice per photo | Healthy alarms out of 138 |
|---|---:|---:|---:|---:|---:|---:|
| Previous inspector | 86.731 / 86.826% | 76.283 / 79.000% | 86.583 / 86.715% | 70 / 71 | 65.165 / 67.631% | 5 / 6 |
| Broad warnings | 86.731 / 86.826% | 78.173 / 79.000% | 86.607 / 86.715% | 71 / 71 | 67.090 / 67.631% | 5 / 6 |
| Shape and extension | 86.731 / 86.826% | 77.819 / 79.909% | 86.605 / 86.727% | 70 / 71 | 65.843 / 68.023% | 5 / 6 |
| Both | 86.731 / 86.826% | 79.668 / 79.909% | 86.629 / 86.727% | 71 / 71 | 67.769 / 68.023% | 5 / 6 |

The broad check recovered one previously missed photo in the first run. On photo 056 the first run previously marked two correct pixels. This check increased the overlap to 597 of 759 pixels. In the second run the earlier network already located both additions.

The shape comparison reduced the total number of incorrect pixels, although individual examples sometimes got worse. On photo 052 the count of missed and excess pixels fell from 340 / 377 to 169 / 169. On photo 051 the same count fell from 254 to 212 in the first run and rose from 120 to 212 in the second. Across photos 045 to 064 the two checks together reduced errors from 6,230 / 4,672 to 4,492 / 4,279. Both runs still missed ten damaged photos and structural Dice remains below 85%.

## Reproduction

The report refits the layout on each collection. Only pushpins qualified. For pushpins the report refits the earlier detector stages and verifies the previous pooled scores and counts before evaluating the new masks. The other four products reuse archived results. Run in the project Python environment from the repository root.


```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_recast_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_recast_42.txt) · [Seed 7 report](shared_recast_7.txt)
