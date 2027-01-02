# Can a matcher learn from many healthy patches?

The [previous network](SHARED_PATCH_COUNTER.md) saw one reference pattern per product. With screw bags left out of neural training, it counted four recurring shapes correctly in only 7 / 4 of 60 healthy validation bags. We now train the network to recognize a transformed copy of any of thousands of healthy crops. A separate statistical classifier learns how the target's strongest examples differ from its other candidates.

**Healthy validation agreement reached 58 / 57 of 60 bags with bags excluded from encoder training.** This is transfer of a feature extractor. The procedure still needs healthy target photos for discovery, fitting the classifier and calibration. The raw template already reproduced the count in 51 bags. Only screw bags qualified for localization out of the five collections, and the simpler pixel classifier remained competitive.

## What changes?

1. Reuse the [earlier discovery procedure](SHARED_OCCURRENCES.md) on 96 healthy training photos per product. Find the strongest drop in recurring pattern responses. Extract the top 21 separate candidates in each image, producing 2,016 patches per product. Resize each patch to 11 by 11, subtract its mean and normalize its contrast.
2. In each of 250 training steps, draw 96 patches with replacement. Turn copies by a multiple of 90 degrees and add noise. The neural network maps each patch to 48 numbers. It learns to pick the corresponding copy from the batch using cosine similarity. No product names or annotated defects enter this task.
3. Average the features across four orientations. On the target's healthy training photos, use the discovered count to split the strongest candidates from the rest. Learn a linear discriminant from the difference in class means and the regularized within-class covariance. It ranks the original 21 candidates. It cannot recover an item outside this set.
4. Keep the existing count agreement and outline rules. A count must recur in at least 80% of training photos and separately in 80% of validation photos. A shortage highlights the region where the part usually appears. A surplus highlights all competing candidates. A single correct pixel counts as a hit.

The earlier comparison network scanned all positions directly. This experiment also changes the candidate set, target fitting and normalization. Comparing trained, untrained and pixel features under identical ranking rules helps separate these effects.

## Counting and localization on screw bags

Pairs give seeds 42 and 7. The first table uses the original warning limits. The last expected match must be weaker than all 96 training examples to signal a shortage. The first extra match must be stronger than all its training examples to signal a surplus.

| Representation | Healthy validation count out of 60 | Logical hits out of 137 | Pooled logical Dice | Healthy test alarms out of 122 |
|---|---:|---:|---:|---:|
| Template alone | 51 / 51 | 21 / 21 | 20.218 / 20.218% | 1 / 1 |
| Normalized pixels | 56 / 56 | 23 / 23 | 24.178 / 24.178% | 0 / 0 |
| Untrained network | 57 / 56 | 25 / 21 | 27.999 / 22.550% | 0 / 0 |
| Trained on all five | 59 / 56 | 26 / 21 | 27.900 / 20.721% | 1 / 0 |
| Trained on the other four | 58 / 57 | 24 / 17 | 27.926 / 12.532% | 1 / 0 |

## How sensitive is the warning to one healthy photo?

With the target excluded in seed 7, only five test images fell below the weakest training score for the fourth candidate. Seventeen fell below the second weakest. We repeated the comparison ignoring just the weakest training score when setting the shortage limit. No examples were removed from training. The surplus limit, eligibility and ranking stayed fixed.

| Representation | Logical hits out of 137 | Pooled logical Dice | Physical hits out of 82 | Healthy test alarms out of 122 |
|---|---:|---:|---:|---:|
| Template alone | 24 / 24 | 26.178 / 26.178% | 5 / 5 | 1 / 1 |
| Normalized pixels | 25 / 25 | 27.637 / 27.637% | 4 / 4 | 0 / 0 |
| Untrained network | 25 / 23 | 27.999 / 26.207% | 4 / 3 | 0 / 0 |
| Trained on all five | 26 / 25 | 27.566 / 27.999% | 5 / 5 | 2 / 0 |
| Trained on the other four | 24 / 26 | 27.926 / 27.444% | 5 / 4 | 1 / 0 |

The second cutoff narrowed the gap between seeds, but added a healthy alarm for the shared model in seed 42. A neural advantage over normalized pixels remains unproven. The best neural count still missed 111 logical bags. A substitution can preserve the total. The next comparison should check whether the candidate features distinguish part identities and their expected quantities. This is retrospective development on familiar data. The main inspector stays unchanged.

## Reproduction

The [report](shared_patch_queries_results.txt) lists product, seed, representation, proposed count, training agreements and validation agreements. Active rows append two sets of six results, original then revised. Each set gives logical Dice, logical hits, structural Dice, physical hits, combined Dice and healthy alarms. Dice values are pooled percentages. Inactive rows skipped localization.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=65536
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
.artifacts/vision/bin/python -B -m normal_parts.shared_patch_queries "${roots[@]}" |
    diff -u shared_patch_queries_results.txt -
.artifacts/vision/bin/python -B -m unittest tests.test_shared_patch_queries tests.test_shared_patch_counter
```
