# A shared surface detector for five products

The [learned inventory](PARTIAL_PARTS.md) missed 70 and 69 of 82 damaged bags. A foreign object can leave the inventory entirely intact. We tested one surface network across all five categories to find unusual combinations of appearance and position.

## What the model sees

Each category supplies normal reference photos. The same code builds twelve tables of three measurements each. Some describe brightness, color differences, fine detail and contrast. Others include the pixel's relative location. The reference set takes every third normal training image starting with the first. For each combination we record its frequency and distance to a combination seen at least three times. All inputs are measured on a grid with a quarter of the image width and height.

A fixed comparison averages the twelve log distances. The neural version receives both distance and rarity for each table. It trains on 800 simulated alterations distributed equally across the categories. We paste a patch from another product's normal training image or shift the color of a region. Forty separate good training photos per category supply the source images, beginning at the second photo and stepping by six. The model learns the edited mask. Each seed produces a single network shared across all categories. Category names are used for data organization, never supplied to the network. All five categories contribute to training.

The alarm requires a neighborhood with an unusually high average score. The initial cutoff is the highest peak on healthy validation images. In the local variant we subtract a smoothed map of the usual score plus one standard deviation fitted on another group of good photos, starting at the third photo and stepping by six. The multiscale check uses 3, 7 and 15 grid cells per side. We tested both changes together. The second experiment also changed the outline cutoff from 45% to 40% of the smallest scale's threshold. The local and multiscale comparisons share that setting.

## Standalone structural localization

The table gives pooled structural Dice in percent. Both neural columns show seeds 42 and 7. Healthy false positives count against the pooled results.

| Product | Fixed average | Shared network | Network with local and multiscale checks |
|---|---:|---:|---:|
| Juice bottle | 59.36 | 63.29 / 64.05 | 65.50 / 65.55 |
| Breakfast box | 0.18 | 0.00 / 0.55 | 0.58 / 0.93 |
| Screw bag | 36.57 | 8.72 / 10.56 | 19.20 / 25.23 |
| Pushpins | 9.99 | 14.11 / 16.81 | 4.40 / 4.33 |
| Splicing connectors | 31.82 | 32.41 / 29.63 | 44.59 / 42.90 |
| All five pooled | 22.78 | 22.81 / 23.41 | 24.20 / 24.41 |

The joint check missed 340 and 332 of 432 damaged photos and flagged 24 of 575 healthy ones at each seed. The fixed average missed 324 and flagged 17. On breakfast boxes the joint network missed 89 and 87 of 90 damaged photos. Lowering the original cutoff to the validation 95th percentile produced 52 healthy alarms at each seed. The overall pooled improvements do not establish reliable per-photo localization.

## Combining with the experimental bag inventory

When a surface warning exists we use that outline, otherwise we keep the inventory result. The fixed average with the maximum validation cutoff reached 36.56% and 35.67% structural Dice, up from 4.50% and 7.19%. Logical Dice was 83.51% and 83.48%, combined Dice 82.78% and 82.74%. This recovered a net 17 and 18 physical misses at the cost of one additional healthy alarm per run. Prioritizing the inventory instead yielded 12.26% and 28.48% structural Dice. The shared neural variant with both changes reached only 14.25% and 25.85% with surface priority. We examined these alternatives after seeing the benchmark errors.

## Filling empty predictions in the main detector

We checked the 48 previously missed damaged photos per run. Of the 15 surface variants, all overlapped the marked area on connectors 012 and 019 in run A and connector 019 in run B. No variant overlapped any other complete miss. Agreement is useful for selecting a candidate, but all variants also flagged three good products for which the main detector had no warning.

The revised audit uses a fallback only for empty predictions. It requires a warning from the fixed average, the shared network at the original global cutoff and the same network with local and multiscale checks. It then uses the last outline. This requires agreement on the photograph, not spatial overlap. The fallback uses the shared network initialized at 42 in run A and 7 in B.

We separately measure how unusual the fine color and texture combinations are without any location measurements. The confirmation score is the largest neighborhood average across the image. We calibrated it on all validation photos and training photos excluded from the reference tables for that category. Some of those training photos were used for simulated edits. We first tried the largest normal score. This removed both healthy pushpin warnings but retained one healthy connector. We added one standard deviation of the normal scores as a margin after seeing this error. The connector cutoff rose from 0.879 to 1.084. The good connector scored 0.89 and the two damaged connectors scored 1.33 and 1.56. The same rule is applied to all categories. This choice needs independent blind evaluation.

| Main detector result | Before A / B | With confirmation A / B |
|---|---:|---:|
| Connector structural Dice | 89.01 / 88.07 | 89.17 / 88.15 |
| Connector mean structural Dice | 69.94 / 68.72 | 71.18 / 69.35 |
| All five structural Dice | 86.93 / 87.55 | 86.95 / 87.56 |
| Complete physical misses | 48 / 48 | 46 / 47 |
| Healthy photos flagged | 2 / 2 | 2 / 2 |

Run A recovered 491 of 1,272 marked pixels on connector 012 and 499 of 1,166 on connector 019. Run B recovered 509 of 1,166 on connector 019. The fallback leaves the existing prediction for 012 in B untouched. All logical and good-photo predictions are unchanged. This is a small, retrospective gain. The network alone remains far below the structural target.

## Reproduction

Retraining and running the fallback on all 620 empty predictions in each run reproduced every saved area and intersection count. The other main stages were replayed from their archives.

Use the following argument order because it determines the seeded synthetic donor sampling. The first three commands regenerate the score and pixel-count archives. The second retrains the network and checks that every global maximum control count is unchanged. The live check rebuilds the surface models from normal photographs and reruns the fallback for every empty baseline prediction. It uses saved counts from the previous main stages to identify those images.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
set -- "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
python -m normal_parts.rare_patch_check "$@"
python -m normal_parts.rare_local_check "$@"
python -m normal_parts.rare_confirm "$@"
python -m normal_parts.rare_patch_results
python -m normal_parts.rare_confirm_results
python -m normal_parts.rare_live "$@"
python -m normal_parts.five_product_audit
python -m unittest tests.test_rare_patch tests.test_five_product_audit
```
