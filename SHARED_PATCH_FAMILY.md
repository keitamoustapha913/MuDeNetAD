# Can the inspector discover more parts after counting the first group?

The [compact part counter](SHARED_PATCH_CENTER.md) left 89 / 90 logical screw bag photos without any correctly marked pixel. In each run 13 misses had more than 100,000 annotated pixels each. That size is a diagnostic only. It never enters prediction. We investigated what was left after accounting for the compact parts.

**The new check found two recurring sizes and learned that a healthy bag generally has one of each.** Checking the amount of remaining material and using the classifier to locate extras raised pooled logical Dice above 81% in both runs. It found 73 of 137 logical defects each time with zero alarms on 122 healthy bags. This standalone model remains below the combined and structural targets.

## How the second group was found

The same procedure starts with all five products. Only screw bags passed the existing recurring count check. No product name, number of sizes, expected quantity or part coordinates enter the new model. The first detector and the new detector still rely on designed search and scoring rules.

1. Work on the 128 by 96 grid from the compact detector. Estimate the typical image using the median of 96 healthy training photos. Take absolute differences from this image inside the learned enclosure. Cover the strongest compact matches using half the discovered patch width.
2. Use Otsu's method on the healthy differences inside the enclosure to separate foreground and background. After the compact parts are covered, measure the longer side of a rotated rectangle around each sufficiently large connected region. Consider frequent sizes first, grouping nearby lengths at a scale derived from the compact patch width. Keep a positive quantity only if it occurs in a strict majority of training photos. The procedure can accept more than two sizes or multiple items per size.
3. Align the crops along their longer sides. Compare each crop with its reversal to align asymmetric ends. The median of each group gives a template. Search both directions every five degrees and keep strong matches with limited overlap. The search keeps one more candidate than the expected total to allow a surplus. Touching parts can still interfere with each other.
4. Use the template identities as provisional labels for the expected number of candidates. Treat the next candidate as background. Train a small classifier on aligned crops with added noise. The independent version learns these provisional labels. The joint version also penalizes disagreement between the summed probabilities and the learned healthy counts.
5. Separately fit the [material measurement](SHARED_MOBILE_REMAINDER.md) on the same 96 training photos. It combines brightness and texture measurements that stay consistent across healthy images after covering compact matches. Each warning limit uses the extremes from training and 60 separate healthy validation photos.

Both runs learned lengths of **23 and 33 grid cells**. Before classifier training, the strongest template matches reproduced the expected pair in 76 of 96 training images and 51 / 50 of 60 validation images. These are measurements of appearance and size. We did not independently verify every proposal against a human part label.

## What changed on real defects?

Rows give seeds 42 and 7 on the same photos. All new checks preserve nonempty compact predictions. A hit means at least one correct pixel. A shortage marks the enclosure. For excess material or a size conflict, the detector highlights candidates classified as the most overrepresented size. It can mark multiple parts when their identities are ambiguous.

| Method | Logical hits / 137 | Pooled logical Dice | Mean logical Dice | Healthy alarms / 122 |
|---|---:|---:|---:|---:|
| Compact detector | 48 / 47 | 76.839 / 76.883% | 28.467 / 28.406% | 0 / 0 |
| Joint classifier alone | 74 / 75 | 72.432 / 71.048% | 34.958 / 35.671% | 6 / 8 |
| Low material alone | 62 / 61 | 81.179 / 81.219% | 34.114 / 34.053% | 0 / 0 |
| Low or high material with joint classifier outlines | 73 / 73 | 81.348 / 81.418% | 38.408 / 38.852% | 0 / 0 |
| Material and independent size conflicts | 78 / 78 | 81.050 / 81.191% | 38.948 / 39.620% | 3 / 2 |
| Material and joint size conflicts | 86 / 85 | 80.967 / 81.063% | 41.471 / 41.673% | 3 / 3 |

**Low material alone accounts for most of the pooled improvement.** Large shortage masks can recover many pixels even though the inspector misses most other defects. At the same material thresholds, training with the joint count penalty found eight and seven more logical defects than independent training when size conflicts were enabled. It added one healthy alarm in the second run. Independent training with material limits alone found 74 / 74, one more per run than the joint version.

The material check with joint outlines reached only 76.474 / 77.311% combined Dice and 1.324 / 1.045% structural Dice. It touched 8 / 6 of 82 physical defects. Adding the joint size warning still missed 51 / 52 logical defects. Marking entire components for a length mismatch can include much more material than the actual difference. A useful next test would compare each candidate with its expected replacement and localize just the changed part.

The [earlier span experiment](SHARED_DENSE_SPANS.md) already used elongated shapes with a downstream assumption of one part of each of two lengths. This study tests a variable inventory on the shared patch model. The results are retrospective and specific to the eligible photos. The main inspector stays unchanged.

## Reproduction

The [report](shared_patch_family_results.txt) lists product and seed. Inactive rows skipped the new stage. Family rows list size times quantity and training and validation matches. Miss rows count prior logical misses and those larger than 100,000 annotated pixels. Each remaining row lists training method, check, pooled logical Dice, logical hits, pooled structural Dice, physical hits, pooled combined Dice, healthy alarms and mean logical Dice per defective photo. Dice is in percent.

The checks are the unchanged prior, classifier alone, low material, low or high material, low material plus classifier surplus or mismatch, and low or high material plus classifier mismatch. The report calls the last two `combined` and `amount_mix` respectively.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=65536
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
.artifacts/vision/bin/python -B -m normal_parts.shared_patch_family "${roots[@]}" |
    diff -u shared_patch_family_results.txt -
.artifacts/vision/bin/python -B -m unittest tests.test_shared_patch_family tests.test_shared_patch_center
```
