# Counting patterns that move independently

The [detail experiment](FIXED_DETAIL.md) still missed 97 / 107 logical screw-bag cases at seeds 42 / 7. These accounted for 5,025,312 / 5,186,761 marked pixels, more than any other collection. Several large misses contained four small parts with the wrong mix of appearances. Measuring the total amount of material over an entire photo loses that distinction.

## Finding repeated objects

We ran the existing normal-only patch search on each collection. It looks for a gap between the last recurring peak and the next weaker candidate, then checks whether the peaks move between photographs. The search found a stable moving population only on screw bags. It inferred four centers and a scale of 17 pixels. The other products retain their [earlier standalone predictions](FIXED_DETAIL.md). There is no product name in the selection logic.

We used the lowest fourth response and highest fifth response on good validation photos as separate thresholds. A weak fourth response prompts a shortage warning. A strong fifth response prompts an extra-object warning. These two limits overlap on this collection. The shortage check has priority. The estimated possible region is the convex hull of normal centers, expanded by their inferred scale. It covers 113,678 pixels. This is a coarse indication of where a missing part could have been.

## Recognizing types

The encoder from the [visual quantity experiment](CONSERVED.md) is trained once per seed across all five collections. We reuse its frozen weights on a grid of 8 by 8 patches within each crop. For the first control we average the learned pattern weights across each crop and look for a linear measurement that separates the sorted objects consistently across normal images. Neither seed found a reliable split.

We then use the existing CountNet objective on the same features. The classifier learns confident assignments with stable totals and penalizes collapse into one type. We compare averaging each crop with retaining the spatial layout after averaging rotations and reflections. We start with as many candidate types as discovered objects, up to six, and work down to two. A split needs consistent counts on at least 95% of normal training and validation images separately. The number of consistent validation images must also exceed the best of 100 random permutations of the validation labels.

This experiment uses a shared neural vocabulary, a hand-designed search and a collection-specific classifier. Its selection thresholds and the projection of the possible movement region remain engineered.

## What improved

At both seeds the average features failed to yield a stable type inventory. Preserving layout yielded two classes with two items each. All 60 normal validation bags had those counts. The best shuffled controls matched 33 and 32 bags at seeds 42 and 7 respectively. The validation set participates in model selection. We have no independent component labels confirming what each class represents.

The selected inference rule uses the possible movement region for a shortage or a confident type substitution. A substitution requires that the weakest predicted class margin meet the tenth percentile of weakest margins on normal training photos. Otherwise we keep the preceding standalone detector. An extra peak alone does not justify replacing a local mask with the whole region. With no confidence check the second seed introduced a false alarm on a good bag.

| Screw-bag comparison | Logical Dice 42 / 7 | Mean per logical bag 42 / 7 | Complete logical misses 42 / 7 | Good alarms 42 / 7 |
|---|---:|---:|---:|---:|
| Previous standalone model | 22.95 / 25.08 | 8.36 / 7.75 | 97 / 107 | 0 / 0 |
| Shortage only | 37.94 / 42.80 | 14.42 / 14.28 | 87 / 96 | 0 / 0 |
| Confident type substitution only | 51.04 / 56.61 | 20.65 / 20.68 | 76 / 84 | 0 / 0 |
| Shortage and unfiltered substitution | 63.71 / 69.27 | 28.54 / 28.40 | 62 / 71 | 0 / 1 |
| Shortage and confident substitution | 61.38 / 67.97 | 26.72 / 27.21 | 66 / 73 | 0 / 0 |

Across all five collections pooled logical Dice rose from 34.07% / 33.51% to 46.01% / 47.00%. Complete logical misses fell from 316 / 325 to 285 / 291. Both runs retained the earlier 37 / 44 good-photo alarms. All changes came from the screw bags. The earlier stages were replayed. The two fits independently reproduced the search results, original thresholds and control pixel counts.

Seven physically damaged bags triggered shortage warnings in both runs. Five-product structural Dice fell from 4.14% / 5.52% to 3.83% / 5.06%. This suggests a high priority for the next experiment. Check whether a weak peak is caused by a damaged but present object before projecting a broad missing-object warning. The hybrid inspector is unchanged. The standalone model remains below its targets.

## Reproduction

The first two commands regenerate the archives. The last report audits the controls and uses the name `combined_confident` for the selected comparison. The inference wrapper is `normal_parts.object_partition.PartitionInspector.learn(prior, train, val, seed)` where prior is a fitted DetailInspector with the shared vocabulary.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
roots=(.artifacts/cross/breakfast_box .artifacts/five/splicing_connectors .artifacts/five/pushpins .artifacts/cross/screw_bag ~/Downloads/juice_bottle)
python -m normal_parts.object_quantity_check normal_parts_object_quantity.xz "${roots[@]}"
python -m normal_parts.object_quantity_check normal_parts_object_partition.xz --partition "${roots[@]}"
python -m normal_parts.object_partition_results
python -m unittest tests.test_object_quantity tests.test_object_partition
```
