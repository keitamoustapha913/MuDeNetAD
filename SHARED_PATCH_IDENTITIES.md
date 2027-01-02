# Can the shared patch model learn which parts belong together?

A bag can contain four compact parts and still have the wrong mix. The [previous counter](SHARED_PATCH_QUERIES.md) could only check the total. We now ask whether parts that appear together in healthy photos teach a classifier to distinguish their identities.

**The shared encoder and a classifier fitted on intact healthy bags found 50 / 48 logical defects out of 137.** Counting alone found 26 / 25. When we shuffled parts between bags before fitting the classifier, it found 26 / 26. The gain comes with additional false alarms and broad outlines. The [main inspector](FIVE_PRODUCT_PROGRESS.md#shared-inspector-results) remains unchanged.

## Learning the inventory

The same eligibility test ran on all five products. Only screw bags reproduced a total count in at least 80% of healthy training and validation photos separately. The other four products skipped this experiment's identity check. The two runs use seeds 42 and 7 on the same photos.

1. For each of the 96 healthy training photos, keep the strongest candidates up to the discovered count. Each has the [previous matcher’s](normal_parts/shared_patch_queries.py) features averaged over four orientations.
2. Try grouping them into two through as many types as there are parts using k-means. Keep the grouping with the most photos repeating the same inventory, breaking ties in favor of fewer types. Reject a grouping whose most common inventory omits a type. Require 80% agreement separately on training and validation photos.
3. Start a linear classifier at the nearest group centers. It assigns probabilities to each part. Sum them over the photo and penalize deviations from the expected inventory. A second penalty discourages uncertain classifications. Only this classifier updates during the 200 training steps. The encoder stays fixed.
4. For a wrong mix, measure the smallest gap between the top two class scores among the parts. A single ambiguous identification can explain a mismatch. Require the gap to exceed the largest mismatch gap in healthy validation photos. A count warning takes precedence.
5. For a missing or exchanged part, first highlight the region spanned by healthy center locations. In a separate comparison, use the [enclosure estimate](normal_parts/shared_part_mix.py) derived from average healthy appearance, edges and center positions. Neither outline identifies the exact location of an absent object.

All eligible methods discovered **two parts of one type and two of another**. We supplied no names or counts. Agreement with the expected inventory does not prove that the groups always match human categories.

## What did the intact groups teach the classifier?

With the shared encoder, 88 of 96 training photos initially matched the inventory in both runs. Randomly redistributing the same features across bags reduced agreement to 41 / 34. We kept the original centers and inventory fixed for both classifier initializations. Only the groupings used for the classifier updates changed. Each version calibrated its own confidence limit on the same 60 intact healthy validation photos.

| Shared encoder with different checks | Logical hits / 137 | Pooled logical Dice | Mean logical Dice per photo | Healthy alarms / 122 |
|---|---:|---:|---:|---:|
| Count alone | 26 / 25 | 27.566 / 27.999% | 11.318 / 11.513% | 2 / 0 |
| Nearest center | 56 / 54 | 52.261 / 53.152% | 24.646 / 24.793% | 14 / 12 |
| Nearest center with confidence check | 35 / 36 | 41.382 / 44.812% | 16.174 / 17.450% | 3 / 1 |
| Shuffled groups with confidence check | 26 / 26 | 26.922 / 29.758% | 11.318 / 12.049% | 4 / 0 |
| Intact groups | 52 / 51 | 55.474 / 56.072% | 23.912 / 24.600% | 7 / 8 |
| Intact groups with confidence check | 50 / 48 | 57.316 / 58.976% | 23.786 / 23.932% | 5 / 2 |
| Same check with enclosure outline | 50 / 48 | 73.700 / 76.330% | 28.931 / 29.091% | 5 / 2 |

The classifier trained on intact sets returned the expected mix on 57 / 56 healthy validation photos before calibration. The shuffled control did so on 27 / 14. These results support learning from the original groupings. They do not isolate the effect of every training choice.

## Is neural feature learning necessary?

The enclosure comparison below keeps the identity training and confidence rule fixed. The features also affect candidate ranking. The excluded encoder was trained on the other four products. Its ranking weights, identity classifier, inventory and thresholds still use healthy bags.

| Features | Logical hits | Pooled logical Dice | Mean logical Dice | Healthy alarms |
|---|---:|---:|---:|---:|
| Normalized pixels with learned ranking | 44 / 44 | 71.096 / 71.096% | 26.354 / 26.354% | 2 / 2 |
| Encoder trained on all five | 50 / 48 | 73.700 / 76.330% | 28.931 / 29.091% | 5 / 2 |
| Encoder trained on the other four | 41 / 43 | 66.844 / 67.532% | 23.961 / 25.039% | 2 / 2 |

The shared encoder found more logical defects than normalized pixels, with three extra healthy alarms in seed 42. The excluded encoder fell behind pixels. The untrained encoder failed the identity agreement check in seed 7. These comparisons do not establish reliable transfer to a new product.

## Where the score can mislead

Changing the outline alone increased pooled logical Dice by more than 16 percentage points in each shared run without finding another logical defect. Only seven of 82 damaged bags had any correct pixel in either shared run. Structural Dice fell from 1.217 / 1.224% with counting alone to 0.603 / 0.666% with enclosure outlines. A broad warning can overlap a small damaged part mostly by chance. Combined Dice reached only 68.374 / 70.621%.

The [earlier local detector](SHARED_PART_MIX.md) reached 78.525 / 77.219% pooled logical Dice with no healthy alarms using finer scanning and individual part silhouettes. The current model needs better evidence about which part changed and a way to discover additional families of parts. Results are retrospective on familiar products.

## Reproduction

The [report](shared_patch_identities_results.txt) starts with product, seed, representation, target count and training and validation count agreements. Inactive rows stop there. The next fields are the inventory, training and validation inventory agreements and shuffled training agreement. Unstable rows stop there. The next two fields count healthy validation photos with zero conflict evidence after shuffled and intact training. Each remaining block follows the seven methods above in order and lists pooled logical Dice, logical hits, pooled structural Dice, physical hits, pooled combined Dice, healthy alarms and mean logical Dice. Dice is in percent.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=65536
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
.artifacts/vision/bin/python -B -m normal_parts.shared_patch_identities "${roots[@]}" |
    diff -u shared_patch_identities_results.txt -
.artifacts/vision/bin/python -B -m unittest tests.test_shared_patch_identities tests.test_shared_patch_queries
```
