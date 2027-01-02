# Can one network count recurring shapes across products?

A bag can contain the usual amount of metal while holding the wrong pieces. The [area experiment](SHARED_PATCH_INVENTORY.md) touched a logical defect on only zero and one of 137 bags. This experiment asks whether one neural network can recognize distinct instances of a pattern supplied by healthy photos.

## What the network learns

The [earlier count experiment](SHARED_OCCURRENCES.md) trained a different network on each product. We reuse its discovery step on 96 healthy photos per collection. It searches for a recurring patch and a drop in match quality after some number of appearances. That gives the detector a tentative pattern, width and count without product names, part labels or coordinates. A recurring patch might be a printed marking or background detail.

For each healthy image, take the best 21 separated matches. Treat the first matches up to the proposed count as positive examples and the rest as negatives. Resize each patch and pattern to 11 by 11 so one network can compare them across products. Rotate the patches by quarter turns during training. Each update draws 32 positive and 32 negative examples per training collection. A small network learns from these provisional labels for 400 updates.

We compare two ways to give the network a reference.

* **Side by side** supplies the patch and pattern as separate inputs. In the first layer the pattern can shift the bias for each hidden unit.
* **Paired** subtracts each patch's mean brightness and supplies both the centered patch and its pixelwise product with the pattern, scaled by the patch width of 11. The pattern can now change the weights applied to individual pixels. This also changes brightness handling, so the comparison cannot separate these effects.

For scanning, we fold resizing and the fixed pattern into the first convolution. Tests check that the resulting scores agree with scoring individual crops.

## When does a count qualify?

The threshold lies halfway between the median scores of the last expected match and the next match. At least 80% of healthy training and validation photos must independently reproduce the count. If the check fails we skip localization. An inactive entry provides no evidence about defect detection.

The [report](shared_patch_counter_results.txt) lists product, seed, method, proposed count, training agreements out of 96 and validation agreements. Active rows append pooled logical Dice, logical hits, pooled structural Dice, physical hits, pooled combined Dice and healthy alarms. Scores are percentages. The same [outline procedure](normal_parts/shared_occurrences.py) marks a shortage only below the weakest last expected training match and a surplus only above the strongest extra training match. A shortage marks the region where the part usually appears. A surplus marks all competing candidates. Both can cover substantial healthy material.

The side-by-side runs use all five products (`shared`), only the target (`local`) or the other four (`excluded`). The paired runs use all five (`paired`) or the other four (`transfer`). Excluding a target applies only to training the comparison network. Discovery and calibration still use healthy target photos.

## Did the count transfer?

Each pair shows seeds 42 and 7. Only screw bags qualified for localization. The discovered pattern had four expected appearances. The table shows how often the scanner returned exactly four matches.

| Network training | Inputs | Training agreement out of 96 | Validation agreement out of 60 |
|---|---|---:|---:|
| Target alone | Side by side | 85 / 87 | 55 / 56 |
| All five | Side by side | 78 / 61 | 50 / 43 |
| Other four | Side by side | 19 / 18 | 7 / 4 |
| All five | Paired | 43 / 27 | 29 / 14 |
| Other four | Paired | 13 / 13 | 7 / 9 |

The target-only model passed both times. Training on all five with the same side-by-side inputs passed once. Neither network that excluded bags qualified. In particular, supplying a healthy pattern at inspection time did not compensate for excluding that pattern from training.

## What did the warnings actually find?

| Screw bags | Logical hits out of 137 | Pooled logical Dice | Physical hits out of 82 | Healthy alarms out of 122 |
|---|---:|---:|---:|---:|
| Previous visual area | 0 / 1 | 0.000 / 0.000% | 3 / 2 | 1 / 1 |
| Target-only counter | 21 / 15 | 29.817 / 18.571% | 3 / 0 | 0 / 0 |
| Shared side by side, seed 42 only | 13 | 12.783% | 1 | 0 |
| Earlier [iteratively trained local counter](SHARED_OCCURRENCES.md), coarse scan | 24 / 24 | 27.917 / 28.077% | 6 / 1 | 0 / 0 |

The new local counter improved logical localization over the area experiment in both runs. The earlier local counter still found more defects. Counting only one family cannot identify a substitution that preserves the total. The area and count methods also differ in resolution, inputs, calibration and outlines. This comparison measures the complete methods.

If we substitute the local count report only for collections that pass the healthy checks and retain the [area results](shared_patch_inventory_results.txt) elsewhere, logical hits rise from 162 / 177 to 183 / 191 of 561. Healthy alarms fall from 14 / 18 to 13 / 17 of 575. Physical hits change from 42 / 45 to 42 / 43 of 432. This is arithmetic on separate reports, with no merging of predictions within a photo. The main inspector stays unchanged.

An important limitation is that each product supplies only one template. A network can learn to recognize a familiar product from its template without learning how to match arbitrary patterns. Also, unreliable candidate counts on the other four products can give the shared network incorrect training labels. A useful next test would train on many distinct queries per image with known matches created by transforming healthy crops. This benchmark informed development and leaves blind generalization unproven.

## Reproduction

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=65536
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
.artifacts/vision/bin/python -B -m normal_parts.shared_patch_counter "${roots[@]}" |
    diff -u shared_patch_counter_results.txt -
.artifacts/vision/bin/python -B -m unittest tests.test_shared_patch_counter tests.test_shared_occurrences
```
