# How well can MuDeNetAD inspect five products?

Imagine an inspector who learns by looking at good products. A scratch is a physical problem. A perfectly printed banana label on a bottle of orange juice is a logical problem. In both cases the inspector must highlight the part of the photograph that explains the problem.

We tested 1,568 photographs. There were 575 good products, 561 with logical problems and 432 with physical damage. We ran the evaluation with two different starting points for training, called seeds 42 and 7. Both use the same test photographs.

| Product | Good | Logical defects | Physical damage | Total |
|---|---:|---:|---:|---:|
| Juice bottle | 94 | 142 | 94 | 330 |
| Breakfast box | 102 | 83 | 90 | 275 |
| Screw bag | 122 | 137 | 82 | 341 |
| Pushpins | 138 | 91 | 81 | 310 |
| Splicing connectors | 119 | 108 | 85 | 312 |
| **Total** | **575** | **561** | **432** | **1,568** |

## Latest completed hybrid evaluation

The [item context run](SITE_ITEM_CONTEXT.md#complete-five-product-verification) passed all 15 pooled targets at both seeds. Logical Dice was 91.609 / 91.535%, structural Dice was 87.539 / 86.706% and combined Dice was 91.203 / 91.049%. Both runs overlapped all logical cases with no healthy alarms. The detector missed 62 / 63 damaged products. Mean combined Dice per defective photo was 76.960 / 76.756%. These are retrospective hybrid results. The standalone neural experiments below remain separate.

## Earlier audited shared inventory results

The [learned connector margins](SITE_LINK_EDIT.md#fresh-verification-in-the-shared-inventory-pipeline) and [selected breakfast box outlines](SITE_CUT_EXTENT.md) are optional. The table uses both. Pairs show seeds 42 and 7.

| Product | Pooled logical Dice | Pooled structural Dice | Pooled combined Dice | Mean combined Dice per defective photo |
|---|---:|---:|---:|---:|
| Juice bottle | 86.91 / 87.06% | 85.84 / 86.09% | 86.79 / 86.96% | 81.28 / 80.99% |
| Breakfast box | 87.47 / 86.47% | 89.68 / 88.84% | 87.98 / 87.02% | 74.31 / 72.97% |
| Screw bag | 94.13 / 94.24% | 86.02 / 86.37% | 93.98 / 94.09% | 80.96 / 80.84% |
| Pushpins | 91.40 / 91.62% | 85.75 / 86.10% | 91.31 / 91.54% | 82.27 / 83.03% |
| Splicing connectors | 95.44 / 95.38% | 88.38 / 87.95% | 95.07 / 94.99% | 82.10 / 81.50% |
| **All five** | **91.66 / 91.54%** | **88.44 / 87.96%** | **91.35 / 91.20%** | **80.3255 / 80.0125%** |

All 15 pooled targets passed at both seeds. The detector overlapped all 561 logical cases and missed 16 of 432 damaged products in each run. It flagged 8 and 9 of 575 healthy products. Mean structural Dice remains 74.03% and 73.69%. The second mean combined score is barely above 80%. These are retrospective hybrid results on a familiar benchmark. The following experiments separately test what can be learned with fewer hand-designed rules.

## Latest experimental results with learned layouts

The [opening texture model](SITE_INVENTORY_CONFLICTS.md#following-rough-edges-near-openings) learns how much fine texture is normal for a given surface. It improved nine of thirteen packaging outlines in both runs. The replay keeps prior counts for the other four products. Pairs show seeds 42 and 7.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 88.082 / 88.028 | 87.348 / 86.881 | 87.996 / 87.897 |
| Breakfast box | 85.854 / 86.263 | 85.880 / 85.866 | 85.871 / 86.208 |
| Screw bag | 94.846 / 91.916 | 83.939 / 83.719 | 94.619 / 91.748 |
| Pushpins | 91.962 / 92.180 | 85.654 / 86.073 | 91.866 / 92.087 |
| Splicing connectors | 95.492 / 95.432 | 85.133 / 85.352 | 94.940 / 94.895 |
| **All five pooled** | **91.706 / 90.861** | **85.985 / 85.893** | **91.153 / 90.393** |

**14 of 15 product targets passed at both seeds.** Pooling all five products clears all three thresholds, but screw bag structural Dice remains below 85%. Predictions overlapped 370 / 364 of 432 damaged products and 545 / 538 of 561 logical cases. They flagged 9 / 10 of 575 healthy products. Mean combined Dice per defective photo was 74.117 / 73.214%. These are retrospective results with engineering choices informed by test failures.

## Previous bent rim comparison

The [bent rim network](SITE_INVENTORY_CONFLICTS.md#learning-how-a-ring-bends) learns to recognize material that moved inward or outward alongside a gap. All four changed screw bags improved in both runs. The replay keeps prior counts for the other four products. Pairs show seeds 42 and 7.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 88.082 / 88.028 | 87.348 / 86.881 | 87.996 / 87.897 |
| Breakfast box | 85.854 / 86.263 | 85.880 / 85.866 | 85.871 / 86.208 |
| Screw bag | 94.846 / 91.916 | 83.441 / 83.248 | 94.611 / 91.740 |
| Pushpins | 91.962 / 92.180 | 85.654 / 86.073 | 91.866 / 92.087 |
| Splicing connectors | 95.492 / 95.432 | 85.133 / 85.352 | 94.940 / 94.895 |
| **All five pooled** | **91.706 / 90.861** | **85.955 / 85.866** | **91.151 / 90.391** |

**14 of 15 product targets passed at both seeds.** Pooling all five products clears all three thresholds, but screw bag structural Dice remains below 85%. Predictions overlapped 370 / 364 of 432 damaged products and 545 / 538 of 561 logical cases. They flagged 9 / 10 of 575 healthy products. Mean combined Dice per defective photo was 74.074 / 73.170%. These are retrospective results with engineering choices informed by test failures.

## Previous repeat check

The [surface repeat check](SITE_INVENTORY_CONFLICTS.md#checking-a-repeating-surface) learns how far apart similar surface details appear on aligned normal parts. It recovered a damaged screw in both runs and a length mismatch in the second run. The replay keeps prior counts for the other four products. Pairs show seeds 42 and 7.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 88.082 / 88.028 | 87.348 / 86.881 | 87.996 / 87.897 |
| Breakfast box | 85.854 / 86.263 | 85.880 / 85.866 | 85.871 / 86.208 |
| Screw bag | 94.846 / 91.916 | 82.952 / 82.692 | 94.603 / 91.730 |
| Pushpins | 91.962 / 92.180 | 85.654 / 86.073 | 91.866 / 92.087 |
| Splicing connectors | 95.492 / 95.432 | 85.133 / 85.352 | 94.940 / 94.895 |
| **All five pooled** | **91.706 / 90.861** | **85.925 / 85.831** | **91.148 / 90.387** |

**14 of 15 product targets passed at both seeds.** Pooling all five products clears all three thresholds, but screw bag structural Dice remains below 85%. Predictions overlapped 369 / 364 of 432 damaged products and 545 / 538 of 561 logical cases. They flagged 9 / 10 of 575 healthy products. Mean combined Dice per defective photo was 73.897 / 73.057%. These are retrospective results with engineering choices informed by test failures.

## Previous rare color review

The [rare color review](SITE_INVENTORY_CONFLICTS.md#distinguishing-stains-from-reflections) learns from simulated stains and requires a stronger color patch than any seen on healthy products. Four screw bags improved and three regressed in both runs. The replay keeps prior counts for the other four products. Pairs show seeds 42 and 7.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 88.082 / 88.028 | 87.348 / 86.881 | 87.996 / 87.897 |
| Breakfast box | 85.854 / 86.263 | 85.880 / 85.866 | 85.871 / 86.208 |
| Screw bag | 94.846 / 91.903 | 82.756 / 82.495 | 94.600 / 91.714 |
| Pushpins | 91.962 / 92.180 | 85.654 / 86.073 | 91.866 / 92.087 |
| Splicing connectors | 95.492 / 95.432 | 85.133 / 85.352 | 94.940 / 94.895 |
| **All five pooled** | **91.706 / 90.857** | **85.914 / 85.820** | **91.147 / 90.382** |

**14 of 15 product targets passed at both seeds.** Pooling all five products clears all three thresholds, but screw bag structural Dice remains below 85%. Predictions overlapped 368 / 363 of 432 damaged products and 545 / 537 of 561 logical cases. They flagged 9 / 10 of 575 healthy products. Mean combined Dice per defective photo was 73.825 / 72.903%. These are retrospective results with engineering choices informed by test failures.

## Previous learned material outline

The [learned material outline](SITE_INVENTORY_CONFLICTS.md#learning-material-outlines-from-simulated-color-changes) uses synthetic color changes in normal images to correct rough outlines. It improved seven of eight affected screw bags in both runs. The replay keeps prior counts for the other four products. Pairs show seeds 42 and 7.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 88.082 / 88.028 | 87.348 / 86.881 | 87.996 / 87.897 |
| Breakfast box | 85.854 / 86.263 | 85.880 / 85.866 | 85.871 / 86.208 |
| Screw bag | 94.846 / 91.903 | 82.062 / 82.131 | 94.584 / 91.706 |
| Pushpins | 91.962 / 92.180 | 85.654 / 86.073 | 91.866 / 92.087 |
| Splicing connectors | 95.492 / 95.432 | 85.133 / 85.352 | 94.940 / 94.895 |
| **All five pooled** | **91.706 / 90.857** | **85.869 / 85.797** | **91.142 / 90.380** |

**14 of 15 product targets passed at both seeds.** Pooling all five products clears all three thresholds, but screw bag structural Dice remains below 85%. Predictions overlapped 368 / 362 of 432 damaged products and 545 / 537 of 561 logical cases. They flagged 9 / 10 of 575 healthy products. Mean combined Dice per defective photo was 73.714 / 72.782%. These are retrospective results with engineering choices informed by test failures.

## Previous free tip comparison

The [free tip comparison](SITE_INVENTORY_CONFLICTS.md#choosing-one-end-of-a-shortened-part) checks which end of a shortened part still looks intact. It recovered one previously missed damaged bag in both runs. Only screw bags qualified. The replay keeps prior counts for the other four products. Pairs show seeds 42 and 7.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 88.082 / 88.028 | 87.348 / 86.881 | 87.996 / 87.897 |
| Breakfast box | 85.854 / 86.263 | 85.880 / 85.866 | 85.871 / 86.208 |
| Screw bag | 94.846 / 91.903 | 81.108 / 81.342 | 94.561 / 91.688 |
| Pushpins | 91.962 / 92.180 | 85.654 / 86.073 | 91.866 / 92.087 |
| Splicing connectors | 95.492 / 95.432 | 85.133 / 85.352 | 94.940 / 94.895 |
| **All five pooled** | **91.706 / 90.857** | **85.805 / 85.745** | **91.136 / 90.375** |

**14 of 15 product targets passed at both seeds.** Pooling all five products clears all three thresholds, but screw bag structural Dice remains below 85%. Predictions overlapped 368 / 362 of 432 damaged products and 545 / 537 of 561 logical cases. They flagged 9 / 10 of 575 healthy products. Mean combined Dice per defective photo was 73.658 / 72.734%. These are retrospective results with engineering choices informed by test failures.

## Previous shaft context comparison

The [shaft context comparison](SITE_INVENTORY_CONFLICTS.md#using-nearby-texture-to-recognize-altered-ends) learns to recognize changes at the end of a component using both the end surface and the nearby shaft. Only screw bags qualified. The replay keeps prior counts for the other four products. Pairs show seeds 42 and 7.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 88.082 / 88.028 | 87.348 / 86.881 | 87.996 / 87.897 |
| Breakfast box | 85.854 / 86.263 | 85.880 / 85.866 | 85.871 / 86.208 |
| Screw bag | 94.846 / 91.903 | 79.646 / 79.654 | 94.529 / 91.652 |
| Pushpins | 91.962 / 92.180 | 85.654 / 86.073 | 91.866 / 92.087 |
| Splicing connectors | 95.492 / 95.432 | 85.133 / 85.352 | 94.940 / 94.895 |
| **All five pooled** | **91.706 / 90.857** | **85.711 / 85.635** | **91.126 / 90.364** |

**14 of 15 product targets passed at both seeds.** Pooling all five products clears all three thresholds, but screw bag structural Dice remains below 85%. Predictions overlapped 367 / 361 of 432 damaged products and 545 / 537 of 561 logical cases. They flagged 9 / 10 of 575 healthy products. Mean combined Dice per defective photo was 73.500 / 72.563%. These are retrospective results with engineering choices informed by test failures.

## Previous surplus review

The [surplus review](SITE_LENGTH_CONTEXT.md#reviewing-an-apparent-extra-part) compares apparent extra parts to the appearance of normal parts at different rotations. It changed two screw bag predictions per seed. The replay retains previous counts for the other four products. Pairs show seeds 42 and 7.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 88.082 / 88.028 | 87.348 / 86.881 | 87.996 / 87.897 |
| Breakfast box | 85.854 / 86.263 | 85.880 / 85.866 | 85.871 / 86.208 |
| Screw bag | 94.798 / 91.007 | 69.883 / 65.411 | 94.339 / 90.517 |
| Pushpins | 91.962 / 92.180 | 85.654 / 86.073 | 91.866 / 92.087 |
| Splicing connectors | 95.492 / 95.432 | 85.133 / 85.352 | 94.940 / 94.895 |
| **All five pooled** | **91.691 / 90.566** | **85.171 / 84.800** | **91.068 / 90.023** |

**14 of 15 pooled targets passed at both seeds.** Physical damage on screw bags remains below target. The detector overlapped 357 / 348 of 432 damaged products and 541 / 533 of 561 logical cases. It flagged 10 of 575 healthy products in each run. Mean combined Dice per defective photo was 72.040 / 70.936%. These retrospective results include engineered rules and feedback from test errors.

## Previous length and surface review

The [length and surface check](SITE_LENGTH_CONTEXT.md) uses automatically labeled pairs to learn which part is longer. It compares aligned surface windows when the two lengths look compatible. Only screw bags qualified. The five-product replay retains earlier counts for the other four products. Pairs show seeds 42 and 7.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 88.082 / 88.028 | 87.348 / 86.881 | 87.996 / 87.897 |
| Breakfast box | 85.854 / 86.263 | 85.880 / 85.866 | 85.871 / 86.208 |
| Screw bag | 94.767 / 90.978 | 67.979 / 63.665 | 94.288 / 90.470 |
| Pushpins | 91.962 / 92.180 | 85.654 / 86.073 | 91.866 / 92.087 |
| Splicing connectors | 95.492 / 95.432 | 85.133 / 85.352 | 94.940 / 94.895 |
| **All five pooled** | **91.681 / 90.556** | **85.031 / 84.661** | **91.053 / 90.009** |

**14 of 15 pooled targets passed at both seeds.** Physical damage on screw bags remains below target. The detector overlapped 357 / 348 of 432 damaged products and 541 / 533 of 561 logical cases. It flagged 11 of 575 healthy products in each run. Mean combined Dice per defective photo was 71.997 / 70.893%. These retrospective results include engineered rules and feedback from test errors.

## Previous paired views review

The [paired views experiment](SITE_PAIRED_VIEWS.md) checks whether the attachment point at each end predicts the other. Only splicing connectors qualified. We refit on their normal images and rescored all 312 connector photos. The replay keeps the previous counts for the other four products. Pairs show seeds 42 and 7.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 88.082 / 88.028 | 87.348 / 86.881 | 87.996 / 87.897 |
| Breakfast box | 85.854 / 86.263 | 85.880 / 85.866 | 85.871 / 86.208 |
| Screw bag | 94.287 / 90.663 | 61.843 / 59.871 | 93.664 / 90.065 |
| Pushpins | 91.962 / 92.180 | 85.654 / 86.073 | 91.866 / 92.087 |
| Splicing connectors | 95.492 / 95.432 | 85.133 / 85.352 | 94.940 / 94.895 |
| **All five pooled** | **91.530 / 90.453** | **84.583 / 84.369** | **90.872 / 89.887** |

**14 of 15 pooled targets passed at both seeds.** Screw bag structural Dice remains below target. The detector overlapped 351 / 344 of 432 damaged products and 541 / 533 of 561 logical cases. It flagged 11 of 575 healthy products in each run. Mean combined Dice per defective photo was 71.107 / 70.257%. The paired review reuses engineered geometry and learned models from earlier work. These are retrospective results.

## Previous extra material review

The [extra material review](SITE_PAIR_ACCOUNTING.md#localizing-extra-material) outlines material the learned inventory cannot explain. For an apparent duplicate it also marks the matching part. Only screw bags qualified. The replay retains previous counts for the other four products. Pairs show seeds 42 and 7.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 88.082 / 88.028 | 87.348 / 86.881 | 87.996 / 87.897 |
| Breakfast box | 85.854 / 86.263 | 85.880 / 85.866 | 85.871 / 86.208 |
| Screw bag | 94.287 / 90.663 | 61.843 / 59.871 | 93.664 / 90.065 |
| Pushpins | 91.962 / 92.180 | 85.654 / 86.073 | 91.866 / 92.087 |
| Splicing connectors | 85.450 / 86.282 | 29.568 / 25.102 | 81.485 / 81.328 |
| **All five pooled** | **89.446 / 88.556** | **76.358 / 74.975** | **88.193 / 87.193** |

**13 of 15 pooled targets passed at both seeds.** Physical damage on screw bags and connectors remains below target. The detector overlapped 309 / 300 of 432 damaged products and 522 / 515 of 561 logical cases. It flagged 14 / 12 of 575 good products. Mean combined Dice per defective photo was 63.764 / 62.895%. These results include engineered rules and feedback from test errors.

## Previous pair comparison

The [pair and material check](SITE_PAIR_ACCOUNTING.md) reduced false length alarms and recovered broken edges. Only screw bags qualified. The replay retains previous counts for the other four products. Pairs show seeds 42 and 7.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 88.082 / 88.028 | 87.348 / 86.881 | 87.996 / 87.897 |
| Breakfast box | 85.854 / 86.263 | 85.880 / 85.866 | 85.871 / 86.208 |
| Screw bag | 93.999 / 90.270 | 56.407 / 53.230 | 93.285 / 89.503 |
| Pushpins | 91.962 / 92.180 | 85.654 / 86.073 | 91.866 / 92.087 |
| Splicing connectors | 85.450 / 86.282 | 29.568 / 25.102 | 81.485 / 81.328 |
| **All five pooled** | **89.358 / 88.429** | **76.048 / 74.491** | **88.086 / 87.028** |

**13 of 15 pooled targets passed at both seeds.** Physical damage on screw bags and connectors remains below target. The detector overlapped 302 / 295 of 432 damaged products and 522 / 515 of 561 logical cases. It flagged 14 / 12 of 575 good products. Mean combined Dice per defective photo was 63.173 / 62.339%. These results include engineered rules and feedback from test errors.

## Previous size comparison

The [component size experiment](SITE_TEMPLATE_RADIUS.md) learned to recognize enlarged and shrunken examples of recurring parts. Only screw bags qualified. The replay retains previous counts for the other four products. Pairs show seeds 42 and 7.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 88.082 / 88.028 | 87.348 / 86.881 | 87.996 / 87.897 |
| Breakfast box | 85.854 / 86.263 | 85.880 / 85.866 | 85.871 / 86.208 |
| Screw bag | 93.742 / 89.839 | 47.731 / 41.288 | 92.952 / 88.973 |
| Pushpins | 91.962 / 92.180 | 85.654 / 86.073 | 91.866 / 92.087 |
| Splicing connectors | 85.450 / 86.282 | 29.568 / 25.102 | 81.485 / 81.328 |
| **All five pooled** | **89.278 / 88.288** | **75.247 / 73.177** | **87.991 / 86.869** |

**13 of 15 pooled targets passed at both seeds.** Physical damage on screw bags and connectors remains below target. The detector overlapped 300 / 291 of 432 damaged products and 522 / 515 of 561 logical cases. It flagged 17 / 16 of 575 good products. Mean combined Dice per defective photo was 62.978 / 61.991%. These results include engineered shape assumptions and feedback from test errors.

## Previous outer matching comparison

The [outer matching experiment](SITE_OUTER_MATCH.md) found a component despite a blocked opening and checked for unusual colors even when the inventory seemed correct. Only screw bags qualified. This replay keeps the previous counts for the other four products. Pairs show seeds 42 and 7.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 88.082 / 88.028 | 87.348 / 86.881 | 87.996 / 87.897 |
| Breakfast box | 85.854 / 86.263 | 85.880 / 85.866 | 85.871 / 86.208 |
| Screw bag | 93.742 / 89.839 | 28.828 / 27.224 | 92.372 / 88.477 |
| Pushpins | 91.962 / 92.180 | 85.654 / 86.073 | 91.866 / 92.087 |
| Splicing connectors | 85.450 / 86.282 | 29.568 / 25.102 | 81.485 / 81.328 |
| **All five pooled** | **89.278 / 88.288** | **73.661 / 71.802** | **87.818 / 86.717** |

**13 of 15 pooled targets passed at both seeds.** Physical damage on screw bags and connectors remains below target. The detector overlapped 294 / 285 of 432 damaged products and 522 / 515 of 561 logical cases. It flagged 17 / 16 of 575 good products. Mean combined Dice per defective photo was 62.277 / 61.299%. These retrospective results include engineered rules and feedback from test errors.

## Previous exterior patch comparison

The [exterior patch review](SITE_EXTERIOR_PATCH.md) looks for exposed background inside a learned enclosure. It recovered 12 missed tears at each seed. Only screw bags qualified. This replay keeps the previous counts for the other four products. Pairs show seeds 42 and 7.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 88.082 / 88.028 | 87.348 / 86.881 | 87.996 / 87.897 |
| Breakfast box | 85.854 / 86.263 | 85.880 / 85.866 | 85.871 / 86.208 |
| Screw bag | 93.742 / 89.839 | 18.222 / 17.809 | 91.266 / 87.410 |
| Pushpins | 91.962 / 92.180 | 85.654 / 86.073 | 91.866 / 92.087 |
| Splicing connectors | 85.450 / 86.282 | 29.568 / 25.102 | 81.485 / 81.328 |
| **All five pooled** | **89.278 / 88.288** | **71.105 / 69.270** | **87.497 / 86.392** |

**13 of 15 pooled targets passed at both seeds.** Physical damage on screw bags and connectors remains below target. Across the five collections, overlap rose to 288 / 277 of 432 damaged products. The detector still overlapped 522 / 515 of 561 logical cases and flagged 17 / 16 of 575 good products. Mean combined Dice per defective photo was 61.560 / 60.466%. These are retrospective results with engineered selection and outline rules.

## Previous moving label comparison

The [moving label experiment](SITE_REGISTERED_PARTS.md) learned how much room each component needs from good examples of each product variety. Only bottles qualified at both seeds. The replay uses the previous results for the other four products. Pairs show seeds 42 and 7.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 88.082 / 88.028 | 87.348 / 86.881 | 87.996 / 87.897 |
| Breakfast box | 85.854 / 86.263 | 85.880 / 85.866 | 85.871 / 86.208 |
| Screw bag | 93.742 / 89.839 | 9.735 / 10.520 | 90.919 / 87.153 |
| Pushpins | 91.962 / 92.180 | 85.654 / 86.073 | 91.866 / 92.087 |
| Splicing connectors | 85.450 / 86.282 | 29.568 / 25.102 | 81.485 / 81.328 |
| **All five pooled** | **89.278 / 88.288** | **70.140 / 68.506** | **87.392 / 86.312** |

**13 of 15 pooled targets passed at both seeds.** All five passed logical and combined Dice. Screw bags and connectors still missed the structural target. Across all five products the detector highlighted at least part of 522 / 515 of 561 logical defects and 276 / 265 of 432 physical defects. It flagged 17 / 16 of 575 good products.

A large defect contributes more pixels to pooled Dice than a small one. Giving every defective photo equal weight, mean combined Dice was 60.523 / 59.437%. The detector completely missed 41 / 47 of 90 damaged breakfast boxes despite passing the pooled threshold. These runs still involve hand-designed rules and development feedback from the benchmark.

## Previous material comparison

The [material detector](SITE_MATERIAL_FLOW.md) learns which textures belong in each region and looks for mixtures, gaps and misplaced material. A [comparison with four groups of healthy examples](SITE_MATERIAL_MEMORY.md) checks otherwise empty predictions. Only breakfast boxes qualified. The five-product replay retains earlier counts for the other collections. Pairs show seeds 42 and 7.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 85.262 / 85.173 | 56.119 / 58.522 | 80.496 / 80.727 |
| Breakfast box | 85.854 / 86.263 | 85.880 / 85.866 | 85.871 / 86.208 |
| Screw bag | 93.742 / 89.839 | 9.735 / 10.520 | 90.919 / 87.153 |
| Pushpins | 91.962 / 92.180 | 85.654 / 86.073 | 91.866 / 92.087 |
| Splicing connectors | 85.450 / 86.282 | 29.568 / 25.102 | 81.485 / 81.328 |
| **All five pooled** | **88.838 / 87.851** | **63.597 / 62.772** | **86.183 / 85.173** |

**12 of 15 pooled targets passed at both seeds.** Pushpins and breakfast boxes pass all three. Juice bottles, screw bags and splicing connectors still fall short on structural Dice. Across all five collections the detector overlapped 501 / 498 of 561 logical cases and 239 / 231 of 432 damaged products. It flagged 15 / 12 of 575 healthy products. Mean combined Dice per defective photo was 54.058 / 53.430%.

Breakfast-box damage overlap rose from 28 / 28 to 49 / 43 of 90. Both runs overlapped all 83 logical cases. Just 15 large defects contribute over 82% of the annotated structural pixels. Mean structural Dice per damaged box was only 35.628 / 31.953%. The system still uses engineered rules, and benchmark feedback informed development.

### Before the material review

The [shape review](SITE_CELL_POSE.md) checks bent, broken, foreign and recolored objects inside automatically discovered compartments. Only pushpins qualified in the five-product replay. The other four products retain the preceding predictions. Pairs show seeds 42 and 7.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 85.262 / 85.173 | 56.119 / 58.522 | 80.496 / 80.727 |
| Breakfast box | 83.021 / 83.839 | 67.917 / 66.649 | 80.510 / 80.720 |
| Screw bag | 93.742 / 89.839 | 9.735 / 10.520 | 90.919 / 87.153 |
| Pushpins | 91.962 / 92.180 | 85.654 / 86.073 | 91.866 / 92.087 |
| Splicing connectors | 85.450 / 86.282 | 29.568 / 25.102 | 81.485 / 81.328 |
| **All five pooled** | **88.162 / 87.290** | **54.679 / 53.562** | **84.776 / 83.759** |

**11 of 15 pooled targets passed at both seeds.** Pushpins now pass all three. The other four still fall short on structural Dice. Pushpin damage overlap rose from 35 to 78 of 81. Across all five products, predictions overlapped 499 / 495 of 561 logical cases and 218 / 216 of 432 damaged products. Healthy alarms remained at 16 / 11 of 575. Mean combined Dice per defective photo was 52.418 / 52.028%. The experiment reuses hybrid shape models and manually designed checks. Test feedback informed development.

### Before the shape review

The [repeated compartment review](SITE_CELL_PALETTE.md) compares learned inventory, reconstructed divider profiles and unfamiliar colors. Only pushpins qualified. Each pair shows seeds 42 and 7. We combined the new predictions with per-photo counts from the previous five-product evaluation.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 85.262 / 85.173 | 56.119 / 58.522 | 80.496 / 80.727 |
| Breakfast box | 83.021 / 83.839 | 67.917 / 66.649 | 80.510 / 80.720 |
| Screw bag | 93.742 / 89.839 | 9.735 / 10.520 | 90.919 / 87.153 |
| Pushpins | 91.962 / 92.180 | 51.702 / 51.787 | 91.432 / 91.647 |
| Splicing connectors | 85.450 / 86.282 | 29.568 / 25.102 | 81.485 / 81.328 |
| **All five pooled** | **88.162 / 87.290** | **54.294 / 53.180** | **84.737 / 83.720** |

All ten logical and combined targets passed. No structural target passed. Mean combined Dice per defective photo was 48.684 / 48.228%. Predictions overlapped 499 / 495 of 561 logical cases and 175 / 173 of 432 damaged products. Healthy alarms fell to 16 / 11 of 575. The benchmark informed development and the detector still uses engineered decisions.

### Before the repeated compartment review

The [compartment footprint](SITE_CELL_FOOTPRINT.md) narrows missing-item warnings to the area where objects can move. The [variant outline review](SITE_VARIANT_ENVELOPE.md) follows moving component edges in each image. The table uses both. Each pair shows seeds 42 and 7.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 85.262 / 85.173 | 56.119 / 58.522 | 80.496 / 80.727 |
| Breakfast box | 83.021 / 83.839 | 67.917 / 66.649 | 80.510 / 80.720 |
| Screw bag | 93.742 / 89.839 | 9.735 / 10.520 | 90.919 / 87.153 |
| Pushpins | 88.542 / 88.976 | 3.510 / 3.506 | 82.249 / 81.583 |
| Splicing connectors | 85.450 / 86.282 | 29.568 / 25.102 | 81.485 / 81.328 |
| **All five pooled** | **87.841 / 86.993** | **50.650 / 49.199** | **83.938 / 82.851** |

All five logical and all five combined targets passed in both runs. No structural target passed. The ten passing scores stayed above 80% when removing any single test photo. Mean combined Dice per defective photo was 45.564 / 45.065%. Predictions overlapped 489 / 485 of 561 logical cases and only 156 / 155 of 432 damaged products. The detector flagged 46 / 43 of 575 healthy products. The largest shortfall is physical damage localization. This pipeline still uses hand-designed decisions and has received benchmark feedback.

### Before the footprint and variant outline reviews

The [inventory texture review](SITE_SPECTRUM.md) reduced oversized warnings on screw bags. The [color and item review](SITE_COLOR_INVENTORY.md) recovered eight logical breakfast boxes per run. The [partial color experiment](SITE_CHROMA_PROFILE.md) improved the outlines on bottles. We replayed the stages using in-memory predictions and checked which collections qualified using their normal training photographs. Each pair shows seeds 42 and 7.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 82.369 / 82.295 | 55.887 / 57.847 | 78.003 / 78.178 |
| Breakfast box | 83.021 / 83.839 | 67.917 / 66.649 | 80.510 / 80.720 |
| Screw bag | 93.742 / 89.839 | 9.735 / 10.520 | 90.919 / 87.153 |
| Pushpins | 81.694 / 82.097 | 3.416 / 3.424 | 76.224 / 75.690 |
| Splicing connectors | 85.450 / 86.282 | 29.568 / 25.102 | 81.485 / 81.328 |
| **All five pooled** | **86.697 / 85.862** | **50.499 / 48.958** | **82.925 / 81.843** |

All five logical targets and three combined targets passed in both runs. No structural target passed. Giving every defective photo equal weight yields 44.974 / 44.467% combined Dice. Predictions overlapped 489 / 485 of 561 logical cases and 156 / 155 of 432 damaged products. Healthy alarms remained at 46 / 43 of 575. The benchmark informed development. The decisions still include engineered rules and these improvements do not establish blind generalization.

### Registered identities before inventory and color review

The [registered identity comparison](SITE_REGISTERED_IDENTITY.md) learns to recognize the two bottle labels from texture and aligns the warning to each bottle. Only bottles qualified. The five-product pooled logical target now passes at both seeds. Each pair shows seeds 42 and 7.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 78.780 / 78.326 | 55.887 / 57.847 | 75.069 / 74.949 |
| Breakfast box | 69.249 / 69.645 | 68.036 / 66.507 | 69.742 / 69.617 |
| Screw bag | 90.089 / 84.736 | 7.806 / 8.472 | 86.672 / 81.629 |
| Pushpins | 81.694 / 82.097 | 3.416 / 3.424 | 76.224 / 75.690 |
| Splicing connectors | 85.450 / 86.282 | 29.568 / 25.102 | 81.485 / 81.328 |
| **All five pooled** | **82.003 / 80.503** | **49.229 / 47.712** | **78.600 / 76.967** |

Five of 15 product targets passed in each run. Giving each defective photo equal weight yields 42.827 / 42.135% combined Dice. The detector overlapped 481 / 477 of 561 logical cases and only 156 / 155 of 432 damaged products. Healthy alarms remained at 46 / 43 out of 575. The benchmark informed development and these results are retrospective.

### Pair displacement before registration

The [pair displacement experiment](SITE_PAIR_DISPLACEMENT.md) distinguishes one missing end from a missing or displaced assembly. Only connectors qualified. They now pass both logical and combined targets in both runs. The other four products were unchanged. Pairs show seeds 42 and 7.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 66.961 / 66.664 | 47.450 / 53.573 | 64.241 / 64.626 |
| Breakfast box | 69.249 / 69.645 | 68.036 / 66.507 | 69.742 / 69.617 |
| Screw bag | 90.089 / 84.736 | 7.806 / 8.472 | 86.672 / 81.629 |
| Pushpins | 81.694 / 82.097 | 3.416 / 3.424 | 76.224 / 75.690 |
| Splicing connectors | 85.450 / 86.282 | 29.568 / 25.102 | 81.485 / 81.328 |
| **All five pooled** | **80.363 / 78.879** | **47.401 / 46.654** | **77.058 / 75.457** |

Five of 15 product targets passed at each seed. The aggregate logical score exceeded 80% in only one run. Most of the latest gain came from 14 full-image annotations. Mean combined Dice per defective photo was 41.194 / 40.564%. The detector overlapped 481 / 477 logical cases and 156 / 155 damaged products. Healthy alarms fell to 46 / 43 out of 575. The increase in structural Dice came from fewer healthy alarms. This remains a retrospective development benchmark.

### Attachment results before displacement review

The [optional attachment check](SITE_ATTACHMENT_OFFSETS.md) learned that the wire tends to enter both ends at similar heights relative to their centers. It recovered 24 logical connector cases and one damaged connector per run. It also marked excess healthy area on damage. Pairs show seeds 42 and 7.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 66.961 / 66.664 | 47.450 / 53.573 | 64.241 / 64.626 |
| Breakfast box | 69.249 / 69.645 | 68.036 / 66.507 | 69.742 / 69.617 |
| Screw bag | 90.089 / 84.736 | 7.806 / 8.472 | 86.672 / 81.629 |
| Pushpins | 81.694 / 82.097 | 3.416 / 3.424 | 76.224 / 75.690 |
| Splicing connectors | 64.678 / 63.801 | 18.774 / 20.646 | 62.131 / 60.323 |
| **All five pooled** | **76.432 / 74.838** | **44.253 / 45.439** | **73.536 / 71.823** |

Across 993 defective photos the detector overlapped 636 / 631, including 480 / 476 logical cases and 156 / 155 damaged products. Healthy alarms stayed at 55 / 49 out of 575. Mean combined Dice per defective photo was 40.535 / 39.897%. Three of 15 pooled targets passed at each seed.

### Item mixtures and texture before the attachment check

The [item mixture and texture experiments](SITE_TEXTURE_REGIONS.md) improved breakfast-box localization. The network learned a recurring two-to-one mix and used differences in texture to separate neighboring materials. The other four products were unchanged. Pairs show seeds 42 and 7.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Breakfast box | 69.249 / 69.645 | 68.036 / 66.507 | 69.742 / 69.617 |
| All five pooled | 75.385 / 73.774 | 44.564 / 45.754 | 72.638 / 70.914 |

The detector overlapped 18 more defective photos per run without increasing healthy alarms. Only three of the 15 pooled targets passed. Mean combined Dice per defective photo was 38.601 / 37.985%. Physical damage remains the largest gap, with only 155 / 154 of 432 damaged products receiving any correct overlap.

### Previous five-product comparison

The research question is how much of the inspection process the system can discover from healthy examples. The [shared detector](SITE_INVENTORY_ROUTE.md) uses [local comparisons](SITE_LOCAL_REFERENCE.md), [small patches](SITE_PATCH_RECOVERY.md) and [region contents](SITE_REGION_CONTENTS.md). We added two ways to revisit photos where it highlighted nothing. On bottles it can check whether the [fruit label agrees with the surrounding colors](SITE_PART_VOTE.md). On connectors it can check whether the [gap between parts agrees with their sizes](SITE_SPAN_VOTES.md).

A fresh run from the original images reproduced the results for both checks together with `--spans`. Each pair shows seeds 42 and 7. Dice measures how closely the highlighted area matches the annotated defect. Pooled scores count pixels across photos, so large defects have more influence.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 66.961 / 66.664 | 47.450 / 53.573 | 64.241 / 64.626 |
| Breakfast box | 55.404 / 56.410 | 48.167 / 46.101 | 54.518 / 54.775 |
| Screw bag | 90.089 / 84.736 | 7.806 / 8.472 | 86.672 / 81.629 |
| Pushpins | 81.694 / 82.097 | 3.416 / 3.424 | 76.224 / 75.690 |
| Splicing connectors | 57.885 / 56.361 | 19.450 / 21.578 | 56.010 / 53.652 |
| **All five** | **72.180 / 70.739** | **34.677 / 35.805** | **68.730 / 67.130** |

The two additions raised the number of defective photos with any correct overlap from 551 / 543 to 593 / 588 out of 993. Healthy alarms stayed at 55 / 49 out of 575. Only three of the 15 pooled targets passed in each run. Giving each defective photo equal weight yields 36.620 / 35.988% combined Dice. Physical damage remains particularly difficult. We saw overlap on only 149 / 148 of 432 damaged products. The benchmark informed development, and simple comparisons remained competitive with learned predictions.

### Earlier experiments

The separate [contrast inventory experiment](SITE_CONTRAST_INVENTORY.md) found a recurring group of four parts in screw bags. Learning their mix raised logical Dice from 35.063 / 30.987% for neural counting alone to 68.319 / 69.048%. The search did not establish reliable inventories across the other four products.

The [length mask network](SITE_LENGTH_MASKS.md) learned from 223 healthy bags with clearly separated lengths. It raised standalone logical Dice to 78.235 / 73.368% and recovered 36 / 32 logical cases, with 3 / 4 more false alarms. Only screw bags qualified for this check.

The [pair identity experiment](SITE_PAIR_IDENTITY.md) learned complementary types from two views of each proposed part. On the separate inventory detector it increased mean logical Dice per screw bag from 46.84 / 44.89% to 65.17 / 59.47%, with one / zero additional healthy alarms. Only screw bags qualified.

[Predicting regions from their peers](SITE_REGION_PREDICTION.md) reduced healthy prediction error on all five products at both seeds. Using the error directly raised pooled logical Dice from 32.95% to 34.96 / 35.09%. Simple strips remained competitive with discovered regions.

[Following moving members](SITE_MOVING_MEMBERS.md) improved on fixed crops as a fallback for the full-image predictor. With missing-region checks the detector overlapped 302 / 296 defective photos compared with 178 / 170 before fallback. Healthy alarms rose from 33 / 29 to 47 / 43.

The [erasure and shortening experiment](SITE_ERASED_INVENTORY.md) reached 88.816 / 84.393% pooled logical Dice on screw bags. Tracing visible edges accounted for most of the gain. Mean logical Dice was 46.837 / 44.888%, and structural Dice fell to 2.120 / 3.161% in this standalone experiment.

The [partial damage review](SITE_INVENTORY_DAMAGE.md) reduced large structural warnings on screw bags from 15 / 11 to two per run. Standalone combined Dice reached 86.388 / 81.466%. Structural Dice remained 7.708 / 8.562%, and the second run lost one correct overlap.

The independent [patch range detector](SITE_PATCH_RANGES.md) transferred a neural classifier across four source collections to each fifth target. With a minimum direct signal and neural outline growth it overlapped 116 / 103 of 432 damaged photos with 10 / 9 healthy alarms. Filling empty inventory masks recovered 9 / 10 damaged bags.

The [separate color and copy classifiers](SITE_PATCH_SPECIALISTS.md) tested whether requiring agreement improves outlines. Compared with the original mixed classifier, voting with a healthy median recovered one more damaged photo in each run. Most of the pooled structural improvement came from limiting how far warnings spread.

[Balancing synthetic edits across photos](SITE_PATCH_SPECIALISTS.md#controlling-which-photos-receive-each-edit) increased the copy classifier’s structural Dice in both runs but reduced the number of damaged photos it reached. Relabeling edits that produced no input signal reduced structural Dice in both runs. Neither change is enabled by default.

[Distances from typical appearance](SITE_PATCH_TYPICAL.md) preserved synthetic changes that the normal ranges erased. As a fallback on empty predictions they recovered 17 / 2 more logical photos than an equal-width range fallback, with the same healthy alarm count. Neither approach overlapped any logical screw bags.

The experimental pipeline passes **15 of 15 pooled targets** at both seeds with the [opening boundary check](SITE_BOUNDARY_SUPPORT.md). It trims excess warnings along bag edges. Removing one influential photo can still bring screw-bag structural Dice below 85%. The [smooth object check](SITE_SMOOTH_INSERT.md) recovered two missed bags and improved a third outline in each run, leaving 6 of 82 damaged bags with no overlap at that stage. The [independent surface check](SITE_SINGLE_SURFACE.md) narrowed one oversized warning. The [contour inventory check](SITE_CONTOUR_INVENTORY.md) improved duplicate localization and removed two and four healthy alarms. The [color and texture review](SITE_COLOR_SUPPORT.md) then improved the outlines of two damaged bags in each run without changing the misses. The [scale and angular texture review](SITE_RADIAL_REVIEW.md) reduced complete misses to 5 and 4 of 82 damaged bags. The [sector completion network and profile checks](SITE_SECTOR_COMPLETION.md) improved ten damaged bags and left two complete misses per run. The [insertion network](SITE_INSERT_BOUNDARY.md) refined four more outlines in each run. The [endpoint checks](SITE_TIP_CONTEXT.md) recovered a tear and improved one faint surface. One of 82 damaged bags remains a complete miss in both runs. The [item surface network](SITE_ITEM_SURFACE.md) recovered one damaged breakfast box in each run, leaving 32 and 31 complete misses out of 90. The [centered item network](SITE_ITEM_INJURY.md) reduced these to 28 and 29. The [two-network agreement check](SITE_PEAK_CONTEXT.md) reduced these to 26 and 28 without new healthy alarms. The [shared color transition check](SITE_TRANSITION.md) recovered two damaged connectors in each run and part of one missed breakfast box in the second run.

The [regional material check](SITE_MATERIAL_PRESENCE.md) recovered all remaining logical breakfast box misses. The [direction review](SITE_DIRECTION_REVIEW.md) recovered the last four missed screw bags. Both runs now overlap all 561 logical defects. At that stage eleven logical cases per run scored below 50% Dice. The [missing surface check](SITE_MISSING_SURFACE.md) recovered two damaged tray rims per run with no new healthy alarms. A direct threshold matched the neural outline closely. The [surface mark experiment](SITE_SURFACE_MARK.md) recovered two narrow cuts per run. The table uses the shared neural outline. A simple expanded outline performed better on both cuts. The [joint completion network](SITE_JOINT_COMPLETION.md) improved seven bags with two short screws, leaving four and nine logical cases below 50% Dice across all five products. The [exchange experiment](SITE_EXCHANGE_EXTENT.md) improved 39 and 38 bags with repeated lengths, reducing these counts to one and six. Most of the improvement came from using a broader shaft outline. The [divider reconstruction network](SITE_DIVIDER_CONTEXT.md) improved all 13 missing-divider photos in both runs. The [full-resolution outline network](SITE_CELL_OUTLINE.md) improved all 42 reviewed pushpin trays in both runs. The [exposed tray review](SITE_EXPOSED_REGION.md) improved four partially filled boxes. The table uses the neural contour. A saturation threshold performed slightly better on all four. The [label border comparison](SITE_FRAME_CHOICE.md) corrected one whole-label warning in the second run. The [surplus review](SITE_SURPLUS_VOTE.md) corrected a competing screw-bag warning. All 561 logical photos now reach at least 50% Dice in each run. Pairs show seeds 42 and 7.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Juice bottle | 86.872 / 87.293 | 85.876 / 86.092 | 86.758 / 87.160 |
| Breakfast box | 88.060 / 88.167 | 86.575 / 85.546 | 87.710 / 87.548 |
| Screw bag | 95.743 / 95.503 | 85.227 / 85.256 | 95.531 / 95.299 |
| Pushpins | 93.345 / 93.224 | 85.540 / 86.111 | 93.228 / 93.121 |
| Splicing connectors | 95.492 / 95.432 | 85.476 / 85.699 | 94.955 / 94.910 |
| **All five** | **92.490 / 92.511** | **86.211 / 85.669** | **91.875 / 91.840** |

The [reflection network](SITE_GAP_REFLECTION.md) recovered four and three previously missed breakfast boxes. The [item texture model](SITE_ITEM_DENSITY.md) recovered two more in each run. The [whole-image texture check](SITE_DENSITY_REVIEW.md) recovered two damaged connector wires per run. Mean combined Dice per defective photo reached 78.710% and 78.500%. Both runs missed 28 of 432 damaged products. Healthy alarms remained at 6 and 9 of 575. The detector still uses engineered rules and has benefited from benchmark feedback.

### Earlier improvements

* The [layout check](SITE_LAYOUT_VOTE.md) brought both breakfast-box runs above 85%. Removing one photo leaves the second run at 84.946%. The [texture check](SITE_STABLE_TEXTURE.md) recovered six damaged boxes per run, but 33 and 32 of 90 still had no overlap.
* The [repeating texture experiment](SITE_REPEATED_SURFACE.md) reduced structural misses on screw bags from 21 to 15 per run. The [color review](SITE_COLOR_REVIEW.md) reduced them to 13 and 14. A direct color threshold gave higher mean structural Dice than the learned outlines in both runs.
* The [unexplained material check](SITE_RESIDUE_REVIEW.md) reduced misses to 12 and 11. The [end surface experiment](SITE_END_SURFACE.md) brought them to 10 and 9. The [missing attachment experiment](SITE_FREE_ENDS.md) improved three photos and reduced the misses to 8 in both runs.

## Testing a common neural rule on a held-out product

The [unordered set experiment](SITE_SET_COMPLETION.md) learned to predict a hidden region from the remaining regions on all five products. Discovering two recurring compact types raised screw-bag logical Dice from 30.59% with counting alone to 67.84%. Direct type counts matched the neural method. Across all five products this standalone route reached 33.25% and 33.55% pooled logical Dice.

The [multiple-family experiment](SITE_FAMILY_COMPLETION.md) added two recurring lengths to the compact inventory. Logical overlap rose from 50 to 80 of 137 screw bags, but broad warnings lowered pooled Dice from 67.84% to 57.26%. Direct inventory checks matched neural prediction.

The [endpoint profile experiment](SITE_PROFILE_COMPLETION.md) compared occupied positions along each object with predictions from its partner. Screw-bag logical overlap rose to 132 of 137 in both runs. Five-product standalone logical Dice reached 39.35% and 39.80%. Healthy alarms increased, and direct subtraction remained competitive.

The [reflected view experiment](SITE_PROFILE_VIEWS.md) learned to choose endpoints from four views of each bag. With majority confirmation, healthy alarms fell from 14 and 18 to 10 and 14. Screw-bag logical Dice reached 81.12% and 80.40%, with overlap in 132 and 130 of 137 cases.

The [conserved foreground experiment](SITE_CELL_CONSERVATION.md) learned which pixels move while the total amount inside a region stays consistent. Standalone pushpin logical Dice rose from 3.38% to 91.55% and 91.17%. Across all five products logical Dice reached 58.06% and 57.41%. The standalone connector method still missed every logical case.

The [paired attention experiment](SITE_PAIR_ATTENTION.md) recovered 86 of 108 logical connector cases with zero healthy connector alarms. Connector pooled Dice reached 87.39% and 87.40%, falling to 61.55% and 61.58% after excluding whole-frame annotations. Five-product standalone logical Dice reached 72.00% and 71.51%.

The [patch location experiment](SITE_PATCH_LOCATION.md) discovered a third breakfast-box region by predicting where patches belong. Logical overlap rose from 36 to 72 of 83 boxes with no healthy alarms. Five-product standalone logical Dice reached 75.73% and 75.46%.

The [shared variant templates experiment](SITE_VARIANT_TEMPLATES.md) recovered 124 of 142 logical bottle defects with zero healthy bottle alarms. Five-product standalone pooled logical Dice reached 81.74% and 81.64%, with four of five products above 80%. Breakfast boxes remain below target and mean logical Dice per defective photo is 66.78% and 66.90%. This experiment has not evaluated structural damage.

The [part inventory experiment](SITE_PART_INVENTORY.md) learned a two-to-one mix in a breakfast-box compartment and recovered eight defects without new healthy alarms. All five standalone pooled logical Dice scores now exceed 80% at both seeds. Overall logical Dice reached 83.50% and 83.42%, with mean per defective photo of 68.17% and 68.29%. Standalone structural and combined results remain open.

The [full standalone audit](SITE_COMPLETION_AUDIT.md) measured all 1,568 photos. Eight of 15 pooled targets pass at both seeds. Structural Dice reached 33.92% and 35.77%, combined Dice 75.69% and 76.07%. A local appearance check recovered 20 defective photos per run but added nine healthy alarms. Whole-bag warnings on damaged screw bags are the largest source of excess pixels.

The [visible parts experiment](SITE_VISIBLE_PARTS.md) reduced oversized warnings on damaged bags and excluded visible components from missing-item outlines. Pooled combined Dice reached 82.27% and 82.27% across all five products, with nine of 15 product-level targets met. Structural Dice reached 48.08% and 49.29%. The number of misses stayed unchanged and fewer damaged pixels were covered on screw bags.

The [material mixing and local patch checks](SITE_MATERIAL_INTERLEAVING.md) brought breakfast-box combined Dice to 81.66% and 82.13%. All five standalone products now pass pooled logical and combined Dice at both seeds. Structural Dice reached 59.95% and 60.24% across the five products. Five more damaged boxes were detected in each run, with no new healthy alarms. All five structural targets remain open.

The [paired surface review](SITE_PAIRED_SURFACES.md) raised standalone connector structural Dice from 25.63% to 86.48% at both seeds. Eleven of 15 pooled targets now pass. Structural Dice across all five reached 67.58% and 67.92%. Seven more damaged connectors gained overlap, but 43 of 85 remain complete misses. The surface review uses learned appearance templates and hand-designed rules.

The [mobile object surface review](SITE_CELL_SURFACES.md) raised standalone pushpin structural Dice from 17.48% and 17.40% to 73.82% and 72.35%. It recovered 36 and 30 damaged trays without new healthy alarms. Five-product structural Dice reached 68.26% and 68.71%. All 16 bent-tip examples remain complete misses.

The [extension classifier](SITE_CELL_EXTENSIONS.md) learned from synthetic bends and cuts. It recovered 15 and 14 of the 16 bent tips. Pushpin structural Dice reached 78.76% and 77.05%. Across the five products, 220 and 224 of 432 damaged photos still had no overlap.

The [package review](SITE_PACKAGE_SURFACES.md) raised standalone screw bag structural Dice from 12.24% and 11.00% to 51.84% and 47.11%. It recovered 19 and 17 damaged bags without new healthy alarms. Across all five products, structural Dice reached 71.21% and 71.34%. Eleven of 15 pooled targets pass.

The [shared color network](SITE_CHROMATIC_SHIFT.md) learned from synthetic color changes. It recovered 14 and 18 damaged products across bags, connectors and bottles without changing healthy alarms. Standalone structural Dice reached 71.56% and 71.66%. The detector still missed 187 and 189 damaged products.

The [regional review](SITE_REGION_DEPARTURES.md) narrowed broad compartment warnings. Breakfast box structural Dice rose to 87.26% and 86.10%, bringing the standalone system to 12 of 15 pooled targets. Both runs still missed 50 of 90 damaged boxes. Five-product structural Dice reached 80.13% and 79.11%.

The [frame and scene review](SITE_SCENE_REVIEW.md) raised standalone juice bottle structural Dice to 86.18% and 86.07%. Both runs overlapped all logical bottle defects and 80 of 94 damaged bottles. Thirteen of 15 pooled targets pass. Screw bags and pushpins still fall short on structural Dice.

The [missing end reconstruction](SITE_CELL_RECONSTRUCTION.md) raised standalone pushpin structural Dice to 80.96% and 80.16%. It recovered five and eight previously missed photos. Pushpins and screw bags remain below 85% structural Dice.

The [component edit network](SITE_COMPONENT_EDITS.md) learned outlines from synthetic changes to normal parts. It raised standalone screw bag structural Dice to 62.63% and 56.67%. Both runs recovered three missed defects. The aggregate structural scores reached 85.30% and 84.14%, with 13 of 15 product-level targets met.

The [surplus part classifier](SITE_SURPLUS_PARTS.md) raised mean Dice on 12 bags with extra compact parts from 53.83% to 92.01%. Rejecting one false match removed 9,043 healthy pixels from each run. Standalone screw bag structural Dice rose to 64.59% and 58.39%, with no change to the damaged bags.

The [second length measurement](SITE_SPAN_REVIEW.md) raised standalone screw bag structural Dice to 71.05% and 63.30%. Both runs recovered two logical and three physical defects. Healthy alarms fell from nine to one and from thirteen to eight.

The [blended part experiment](SITE_BLENDED_PARTS.md) taught a network to find faint extra objects using pieces of healthy parts. Standalone screw bag structural Dice rose to 74.09% and 68.96%. The runs recovered four and five missed bags without changing healthy or logical predictions. Texture alone found one more damaged bag per run but produced lower pooled Dice. The standalone system still meets 13 of 15 product targets.

The [endpoint classifier](SITE_ATTACHMENT_IDENTITY.md) learned to distinguish the two ends of intact parts. It improved all three missing-head outlines in both runs. Standalone screw bag structural Dice rose to 76.52% and 71.51%. Across all five products, pooled structural Dice reached 86.24% and 85.12%. Screw bags and pushpins still fall short individually, leaving 13 of 15 product targets met.

The [component identity check](SITE_CELL_IDENTITY.md) recognized eight pushpins in unexpected colors and extended the warnings to include their metal points. It rejected four unrelated objects. Standalone pushpin structural Dice rose to 83.32% and 82.38%, with no change to logical or healthy predictions.

The [surviving point review](SITE_CELL_DIRECTION.md) learned the appearance of a thin extension from healthy objects and used its direction to place missing material. It improved five pushpin outlines in both runs. Pushpin structural Dice reached 85.071% and 84.156%. Fourteen targets pass at seed 42 and thirteen at seed 7.

The [learned centerline](SITE_CELL_CENTERLINE.md) predicts the path of a thin point from its base. Scoring reflected views recovered three missed pushpins in the second run. Structural Dice reached 85.745% and 85.466% on pushpins. Both runs now pass 14 of 15 standalone targets. Screw bag structural Dice is the remaining shortfall. Five damaged pushpins still had zero overlap in both runs.

The [profile inventory review](SITE_PROFILE_INVENTORY.md) distinguishes repeated views of one part from evidence for another part. Screw bag logical Dice reached 92.103% and 91.240%. Structural Dice reached 76.523% and 73.613%. The gain at seed 7 came from clearing three healthy alarms. Neither run improved the outlines on damaged bags.

The [surface coating network](SITE_SURFACE_COATING.md) learned from synthetic materials blended into healthy patches. It recovered four damaged bags per run and improved a fifth. Screw bag structural Dice reached 79.122% and 76.134%. Both runs still pass 14 of 15 pooled targets. Across the five products, 119 of 432 damaged photos had zero overlap in each run, including 50 of 90 damaged breakfast boxes.

The [edge completion network](SITE_EDGE_COMPLETION.md) learned to reconstruct an intact boundary using the opposite side of the package. The review recovered one missed tear and improved three other outlines. Screw bag structural Dice rose to 80.766% and 77.762%. The five-product runs still miss 118 of 432 damaged products each.

The [faint part network](SITE_FAINT_PARTS.md) learned from whole components extracted from healthy photos and blended into new locations at lower contrast. It improved three damaged bags at both seeds. Screw bag structural Dice reached 81.890% and 79.579%. Both runs now overlap 75 of 82 damaged bags. Fourteen of 15 pooled targets pass.

The [misplaced texture review](SITE_MISPLACED_TEXTURE.md) learned where different textures belong from normal compartment interiors. It recovered a missed cereal spill and narrowed an oversized warning. Breakfast-box logical Dice reached 91.208 / 90.744%. Across five products, pooled logical Dice reached 90.486 / 90.073%, with two and five logical misses. Structural results were unchanged.

The [sampling orientation experiment](SITE_MATERIAL_FRAME.md) traced two lost warnings to the sampling grid and patch order. Choosing a common orientation from healthy images made all 79 standalone breakfast-box proposals identical after retraining on a quarter turn. Checking the surrounding material removed a new healthy connector alarm. This test covers one review and a consistent camera turn.

The [learned material mixture](SITE_MATERIAL_MIXTURE.md) recovered two missing-ingredient cases in breakfast boxes at seed 42. Seed 7 had already found them. Five-product pooled logical Dice reached 90.031 / 89.773%. The review ran on all five collections. Its standalone predictions changed after a quarter turn, and it found no reliable material regions on pushpins.

The [surface depression review](SITE_DEPRESSION.md) recovered three damaged breakfast boxes in both runs. Checking a rotated view and similar healthy patches removed the new healthy alarms. Mean structural Dice per damaged box rose to 49.575 / 47.048%. Across five products, 68 / 71 of 432 damaged photos still had no overlap.

The [missing item review](SITE_ITEM_VACANCY.md) narrowed six whole-compartment warnings in breakfast boxes. Mean Dice on those six rose from 50.10% to 88.92 / 89.61%. A simple split by distance already reached 87.57%. Across all five products the replay reached 89.578 / 89.437% pooled combined Dice and 74.320 / 73.953% mean combined Dice per defective photo.

The [compartment boundary predictor](SITE_CELL_BOUNDARIES.md) recovered all 13 missing-divider cases at both seeds. Mean logical Dice per defective pushpin tray rose to 85.518 / 84.141%. Across all five products the mean for individual logical cases reached 80.587 / 80.534%, while structural cases remained at 65.641 / 64.858%.

The [stable surface review](SITE_SURFACE_DISRUPTION.md) checked all five collections with the same rule and recovered three previously missed structural defects in breakfast boxes. Across those photos, mean Dice rose from 72.48% with raw deviations to 78.40 / 78.57% with learned outlines. Mean combined Dice per defective photo across all products reached 72.978 / 72.609% in the replay.

The [synthetic material inserts](SITE_MATERIAL_INSERTS.md) trained a convolutional network to find unfamiliar material inside discovered compartments. This recovered 10 / 8 missed structural cases on breakfast boxes. Mean structural Dice per damaged box reached 44.984 / 42.399%, with 33 / 35 misses remaining. Mean combined Dice per defective photo across all five products reached 72.741 / 72.372% in the replay.

The [item surface comparison](SITE_ITEM_DEPTH.md) recovered seven previously missed damaged breakfast boxes. Mean structural Dice per damaged box rose to 36.923 / 36.421%, with 43 of 90 still missed. Mean combined Dice per defective photo across all five products reached 72.011 / 71.830% in the replay.

The [link continuity model](SITE_LINK_CONTINUITY.md) learned from cuts, overlaps and shifts generated on healthy pairs. It recovered 12 logical and 21 structural connector misses at both seeds. Mean combined Dice per defective connector photo rose to 65.307 / 65.007%. Across all five products the corresponding mean reached 71.681 / 71.500% in the replay.

The [paired attachment predictor](SITE_PAIR_OFFSETS.md) learned to predict the opposite end of a link from healthy pairs. It recovered ten connector position errors at both seeds, raising mean logical Dice per defective connector photo from 55.052 / 55.090% to 63.076 / 63.113%. Twelve interrupted wires still had no overlap.

The [multi-scale template review](SITE_TEMPLATE_SCALE.md) recovered a small extra part at both seeds. This brings screw bag structural Dice to 85.870 / 85.224%. All 15 pooled targets pass at both seeds in the replay. Mean combined Dice per defective photo across all five products is 68.860 / 68.658%, and removing one influential bag brings structural Dice below 85% again.

The [contour pair check](SITE_PAIR_SUPPORT.md) cleared the remaining healthy warnings without changing final overlap on defective photos. Screw bag structural Dice reached 85.640 / 84.991%, leaving seed 7 just below the strict target.

The [brightness-conditioned color review](SITE_CONDITIONAL_TINT.md) improved 15 of 16 changed outlines in both runs. Screw bag structural Dice reached 85.524 / 83.397%. The experimental pipeline passes all 15 pooled targets at seed 42 and 14 at seed 7. Mean combined Dice per defective photo is 68.767 / 68.565% across the five products.

The [template gap experiment](SITE_TEMPLATE_GAPS.md) recovered two broken parts in each run. Screw bag structural Dice reached 84.318 / 82.273%, with four complete misses among 82 damaged bags. Both runs still pass 14 of 15 pooled targets.

The [reflective insertion experiment](SITE_INSERT_SHAPES.md) raised screw bag structural Dice from 81.890 / 79.579% to 83.568 / 81.482%. Both runs recovered one previously missed object and left six of 82 damaged bags without overlap. This experimental pipeline still passes 14 of 15 pooled targets.

The [distant context experiment](SITE_CONTEXT_WEIGHTS.md) trained a shared neural weighting rule on four products at a time. It reduced hidden-region prediction error on healthy examples of every held-out product at both seeds. Better prediction gave only a small increase in correctly located peaks at seed 42, from 314 to 317 of 561 logical cases. This standalone method still struggles with freely moving components.

The [shared patch palette experiment](SITE_PATCH_PALETTE.md) recovered eight and six missed defects across screw bags and connectors. It added no healthy alarms. Pooled structural Dice reached 79.145% and 75.879%, with 86 and 80 complete structural misses. Direct thresholds found the same cases. Neural outlines modestly improved mean coverage.

The [material spread experiment](SITE_MATERIAL_SPREAD.md) raised breakfast-box combined Dice to 84.075% and 81.188%. Its spatial classifier distinguished material scattered across compartments from a shifted boundary. Across five products, pooled logical Dice reached 87.050% and 87.684%, structural Dice 79.041% and 75.790%, and combined Dice 86.223% and 86.768%. Complete misses were unchanged.

The [component-relative patch experiment](SITE_RELATIVE_PATCH.md) recovered six and seven previously missed damaged breakfast boxes and one logical case in each run, with no additional healthy alarms. Across five products, pooled logical Dice reached 87.049% and 87.661%, structural Dice 77.126% and 72.162%, and combined Dice 86.036% and 86.403%. Structural misses fell to 94 and 86 of 432.

The [pushpin damage experiment](SITE_CELL_DAMAGE.md) reduced structural misses from 50 and 46 to 4 and 3 of 81. Juice bottles, pushpins and connectors now pass all three pooled targets in both experimental runs. Breakfast boxes and screw bags still fall short on structural damage. Across all five products, structural Dice reached 75.622% and 69.575%.

The [paired damage review](SITE_PAIR_DAMAGE.md) reduced structural misses on connectors from 65 and 68 to 13 of 85. Connector structural Dice reached 85.133% and 85.352%, but falls below 85% under some single-photo omissions. Across five products pooled logical Dice reached 87.045% and 87.657%, structural Dice 75.150% and 68.687%, and combined Dice 85.811% and 85.964%. Mean logical Dice per defective photo reached 80.472% and 80.505%.

The [shared color outline experiment](SITE_PALETTE_TRANSFER.md) recovered 38 and 36 previously missed damaged photos across five products without adding healthy alarms. Local palettes and a direct outline found the same cases. With one shared outline network, pooled logical Dice reached 87.019% and 87.633%, structural Dice 67.994% and 62.052%, and combined Dice 85.013% and 85.198%. Structural misses fell to 198 and 191 out of 432.

The [reciprocal mixing classifier](SITE_PAIR_TRANSFER.md) trained on four other products and matched a classifier trained on healthy breakfast boxes. Better outlines on seven and six damaged boxes raised five-product structural Dice to 67.236% and 61.326%. Combined Dice reached 84.928% and 85.117%. No additional defective photos were found.

The [material reconstruction experiment](SITE_MATERIAL_REPAIR.md) recovered six more damaged breakfast boxes in both runs. Across five products, pooled structural Dice reached 56.996% and 50.801%, combined Dice reached 84.055% and 84.061%, and logical Dice stayed at 87.001% and 87.616%. The experimental pipeline still missed over half the damaged photos.

The [wider search for damaged parts](SITE_FRAGMENT_VOTE.md#five-product-experimental-replay) raised five-product structural Dice to 49.280% and 45.241%. Both runs found five additional damaged bags. Six large cases contributed most of the correctly identified damage pixels on bags. Only bottles passed the structural target in this experimental pipeline.

The [local damage experiment](SITE_CANDIDATE_DAMAGE.md) reduced large inventory warnings on damaged bags from nine and eleven to two and six. Five-product structural Dice rose to 46.143% and 38.820%. Combined Dice reached 82.292% and 81.494%, with no change in logical localization. Physical damage remains the main weakness of the experimental route.

The [motion and component exchange experiment](SITE_MOTION_SWAP.md) reached 87.001% and 87.616% pooled logical Dice across five products. Each product passed 80% logical Dice at both seeds. The exchange classifier matched masked reconstruction after filtering out unpredictable parts. The full audit found only 39.755% and 35.030% structural Dice, despite combined Dice of 80.824% and 80.360%. These figures describe the experimental route, separate from the hybrid benchmark above.

The [stable compartment experiment](SITE_STABLE_CELLS.md) discovered 15 pushpin compartments and overlapped all 91 logical pushpin defects with zero healthy alarms. Five-product pooled logical Dice reached 82.015% and 82.729%. Mean logical Dice was 65.818% and 66.159%. The neural checks matched simple statistical controls. At that stage bottles accounted for 62 of 87 complete misses.

The [inventory transfer experiment](SITE_EDIT_TRANSFER.md) raised five-product pooled logical Dice to 77.94% and 78.79%. Most of the gain came from adding regional discovery on boxes. Counting learned part types matched the transferred neural classifier on boxes in both runs. The new route still missed 128 of 561 logical cases.

The [connector margin experiment](SITE_LINK_EDIT.md) improved mean Dice on 21 size conflicts from about 73% to 85–86%. Adding paired discovery to the five-product replay reached 71.44% and 73.24% pooled logical Dice. Most of the gain came from the existing paired detector.

The [length edit network](SITE_SPAN_EDIT.md) used the partner’s length to localize 40 and 32 more logical bag defects than its local control at the 0.25 cutoff. Five-product pooled logical Dice reached 58.94% and 61.76% in the replay. Only bags qualified for this check.

The [set edit experiment](SITE_SET_EDIT.md) learned to identify inserted parts and retrieve their outlines from healthy crops. Only bags qualified. Five-product logical Dice reached 55.24% and 57.34% with the existing pattern model on the other collections. Earlier matching produced similar pooled Dice but lower mean Dice.

The [pattern count experiment](SITE_PATTERN_MASS.md) added a network trained on each product’s healthy images. It recovered overlap on 48 and 41 more logical cases. Marking the whole photo on those new alarms scored higher pooled Dice than the proposed outlines, leaving precise localization unresolved.

The [photo-specific location check](SITE_PATTERN_MASS.md#verification-and-a-photo-specific-localization-test) scored 29.25% and 29.17% pooled logical Dice in isolation. Exchanging the same masks between alarmed photos reduced this to 16.00% and 17.91%. The signal remained weak on bags.

The [regional replacement experiment](SITE_SWAP_REPAIR.md) estimated which area would most improve the photo’s pattern counts if restored to its healthy mean. Learning how to combine sizes after adjusting for area reached 35.44% and 35.38% pooled logical Dice. Both runs touched 212 of 561 logical cases and missed every logical bag case.

The [visual pattern count experiment](SITE_SWAP_INVENTORY.md) raised pooled logical Dice with multi-scale agreement from 23.41% and 23.26% for local inputs to 26.12% and 30.91%. Counts helped on bottles and pushpins. Only one of 137 logical bag defects had any overlap per run.

The [calibration study](SITE_SWAP_CALIBRATION.md) found that no single threshold on the original scores could reach 80% pooled logical Dice for any product. Requiring agreement at two window sizes improved standalone pooled logical Dice to 26.04% and 26.01%, with fewer healthy alarms but more completely missed logical cases. Bags, connectors and pushpins remain particularly weak.

In the [distant swap experiment](SITE_DISTANT_SWAP.md), four collections trained a network that inspected the fifth using its healthy reference statistics. Mixing same-position and relocated patches improved standalone logical Dice over the local control from 13.77% to 14.74% and 14.97%. This remains far below the shared inventory model. It has not replaced any inventory predictions.

## Selecting the size of the outline

The [cut outline comparison](SITE_CUT_EXTENT.md) improved Dice on box 056 from 40.93% to 50.68% and from 34.67% to 44.90%. The simpler threshold control matched or exceeded these results. The optional selector reduced accuracy on sharp simulated marks and improved it on faint ones. It left complete misses and healthy alarms unchanged.

Fresh integrated training reproduced the archived predicted area, annotated area and overlap for every breakfast box at both seeds. The second run missed ten damaged boxes and raised no healthy alarms.

## Cuts near moving component edges

The [radial cut experiment](SITE_RADIAL_CUT.md) recovered part of one more damaged fruit in each replay without adding healthy alarms. Complete misses fell to 9 and 10 of 90 damaged boxes and 16 of 432 across all five products at both seeds. The second cut on the same fruit remained undetected.

## Moving surface experiment

The [relief network](SITE_RELIEF.md) recovered part of one additional cut on breakfast box 074 at both seeds, with no new healthy alarms. Complete structural misses on breakfast boxes fell to 10 and 11 of 90. This replay starts from the learned color outline alone. It excludes the separate bottle confirmation in the table below.

## Earlier comparison with both optional color checks

The [combined replay](SITE_CHROMA_FIELD.md) asks whether a color is unusual for its location and checks nearby areas for supporting evidence. The table shows seeds 42 and 7. A complete miss means the prediction did not touch the annotated damage.

| Product | Pooled logical Dice | Pooled structural Dice | Pooled combined Dice | Complete structural misses |
|---|---:|---:|---:|---:|
| Juice bottle | 86.91 / 87.06% | 85.86 / 86.09% | 86.79 / 86.96% | 1 / 0 |
| Breakfast box | 87.47 / 86.47% | 89.66 / 88.82% | 87.98 / 87.01% | 11 / 12 |
| Screw bag | 94.13 / 94.24% | 86.02 / 86.37% | 93.98 / 94.09% | 2 / 3 |
| Pushpins | 91.40 / 91.62% | 85.75 / 86.10% | 91.31 / 91.54% | 3 / 3 |
| Splicing connectors | 94.06 / 94.03% | 88.38 / 87.95% | 93.76 / 93.71% | 0 / 0 |
| **All five** | **91.37 / 91.27%** | **88.44 / 87.94%** | **91.10 / 90.95%** | **17 / 18** |

All 15 pooled targets passed twice. Both runs touched the correct area on all 561 logical cases. They flagged 8 and 9 of 575 healthy products. Large defects have more influence on pooled Dice. Giving every defective photo equal weight yields 80.03% and 79.65% combined Dice. Breakfast boxes account for nearly two thirds of the completely missed physical defects. These optional checks were evaluated by revisiting saved predictions on the development benchmark.

Fresh training with the [learned color outline](SITE_CHROMA_FIELD.md#fresh-training-verification) reproduced all 550 breakfast box records across both seeds. The [coverage audit](SITE_CHROMA_RANK.md#which-missing-defects-can-these-scores-reach) found six missed defects entirely inside detected moving component crops in both runs. Improving the score for stable areas alone is unlikely to recover them.

## Shared inventory model

The [shared inventory comparison](SITE_INVENTORY_TOTALS.md) through the [angular review experiment](SITE_ARC_REVIEW.md) passes all 15 pooled product targets in both replays. Across all five products, structural Dice is 88.373% and 87.865%. A fresh five-product evaluation of the earlier checkpoint completed at both seeds. Later results combine separate product evaluations and paired replays. Fresh runs reproduced all 624 connector records and all 620 pushpin records. Fresh training through the latest angular review and dark fraction checks reproduced all 682 bag and 550 breakfast box records across both seeds. The checks compare photo identifiers, predicted areas, annotated areas and overlaps. In paired replays, the [thin object check](SITE_STROKE.md) recovered four and three damaged boxes and the texture network found one additional logical defect in both runs. The simpler texture control outlined that defect more accurately. [Comparing the mix of patches within each region](SITE_DEPLETION.md) recovered another one and three logical defects. Restricting [component counts](SITE_MIX_RANGE.md) to confident groups inside the learned region recovered the final logical breakfast box at seed 7. The [wire continuity check](SITE_SPAN_PATH.md) recovered all 11 previously missed logical defects in each run. When two screw heads were close, the detector sometimes followed the neighboring screw. Rechecking the direction recovered four and three logical defects. Separating screw tips from adjacent compact objects recovered one further logical defect per run. A network learned which colors belong to each bottle variant and found liquid outside its usual area on one overfilled bottle. Both runs now have at least one correct pixel on all 561 logical photos. This includes partial outlines. Learning which type was overrepresented improved twelve bag outlines. Mean logical Dice on bags rose from 75.39% and 76.49% to 80.17% and 81.27%. A [missing part check](SITE_DEFICIT_REVIEW.md) then raised the first result to 80.84%. All five products now exceed 80% mean logical Dice at both seeds. Learning where parts can move inside the current package improved all 48 missing-part outlines in both runs. Mean logical Dice on bags reached 82.17% and 82.55%, and mean combined Dice reached 80.14% and 80.29%. Following broken rings more closely then raised those combined means to 80.96% and 80.84%.

Small physical defects remain difficult. Aligning the connector housings and learning which appearances belong at each position cut complete misses from 20 to 10 of 85 damaged connectors in each run. Checking fine detail on those aligned parts reduced misses further to seven and six. Comparing the wire with its expected sockets and normal surface recovered six more at each seed, leaving one and zero complete misses. Combining scattered neural warnings within regions of unusual texture improved two connector outlines per seed. All 85 damaged connectors now have some overlap in both replays, with mean Dice of 67.85% and 67.91% at that stage. Learning which sockets are occupied improved seven loose wire outlines per run, raising the means to 71.24% and 71.15%. Following broken wires and learning which pixels look damaged raised those means to 75.88% and 74.72%. Mean combined Dice on connectors reached 80.76% and 80.19%. Four of five products now exceed 80% mean combined Dice at both seeds. Breakfast boxes remain below that target. Learning which areas normally stay the same found two damaged tray edges in both runs. A neural network trained on synthetic marks improved their outlines. A second network compared fine detail against nearby healthy examples and recovered two cracks. Training on artificial translucent patches recovered two more damaged boxes in the first run and one in the second. Predicting a patch from its neighbors recovered another five and ten damaged boxes, with one extra healthy alarm in the first run. Inspecting the exposed surface between moving components recovered four more boxes in each run. A network trained with artificial reflections matched the original reflection rule on real photos and located more simulated changes. A network trained to [reconstruct color and texture together](SITE_MATERIAL_RECONSTRUCTION.md) recovered two and three more damaged boxes. The [texture loss check](SITE_TEXTURE_LOSS.md) found an unusually smooth object and learned its outline from simulated edits. At that stage both runs still missed 18 of 90 damaged breakfast boxes. A [learned texture alarm](SITE_TEXTURE_ALARM.md) more than doubled synthetic hits in both runs but recovered no further real cases. Inspecting the surface of each moving fruit recovered four and two previously missed photos. Training on examples of natural gaps helped distinguish one thin foreign object at both seeds. Measuring the darkest fraction of each material found one more damaged box per run. Mean structural Dice on boxes reached 63.65% and 61.34%. The remaining 12 and 14 complete misses make breakfast boxes the main source of missed damage.

## Earlier hybrid model

The [wire cross-section experiment](SITE_CROSS_SECTION.md) includes the optional checks through `--cross-section`. Each pair shows seeds 42 and 7. Pooled Dice gives large defects more influence. The last column gives each damaged photo equal weight.

| Product | Logical Dice | Structural Dice | Combined Dice | Mean structural Dice per damaged photo |
|---|---:|---:|---:|---:|
| Juice bottle | 85.03 / 85.16% | 86.11 / 86.36% | 85.26 / 85.33% | 76.97 / 77.03% |
| Breakfast box | 88.82 / 88.77% | 87.45 / 87.19% | 88.57 / 88.47% | 61.29 / 59.40% |
| Screw bag | 94.81 / 94.76% | 85.15 / 85.78% | 94.63 / 94.59% | 80.11 / 80.93% |
| Pushpins | 92.00 / 92.00% | 85.33 / 85.22% | 91.90 / 91.90% | 80.32 / 80.06% |
| Splicing connectors | 94.16 / 94.12% | 88.85 / 88.30% | 93.88 / 93.81% | 70.73 / 70.39% |
| **All five** | **91.67 / 91.65%** | **87.16 / 87.02%** | **91.25 / 91.21%** | **73.70 / 73.36%** |

Both replays marked at least one correct pixel in each of the 561 logical cases. Of 432 damaged products, 22 and 24 had no correct pixels. Healthy alarms affected 11 and 7 of 575 photos. A [fresh end-to-end run](SITE_CROSS_SECTION.md#fresh-five-product-verification) reproduced the per-photo pixel counts at both seeds.

[Learning to predict hidden pixels](SITE_GRAIN.md) improved detection of small artificial grain from 2 to 102 of 102 boxes in both runs. With smoothed noise the combined check still found only 2 of 102 small patches. That check preserved the [preceding texture results](SITE_ROUGHNESS.md). The subsequent [color loss check](SITE_PALLOR.md) recovered two bottle defects in both runs without new healthy alarms.

[Learning separate limits for different wire colors](SITE_CROSS_SECTION.md) recovered two narrow marks on connectors. The direct comparison and neural agreement gave identical real-photo counts. Mean combined Dice across all 993 defective photos reached 80.78% and 80.50%.

The newer [shared inventory predictor](SITE_COLOR_DENSITY.md#second-complete-five-product-pass) passed all five logical and combined targets in two full runs. Pooled structural Dice was 53.06% and 50.77%. Bottles cleared 85% in only one run. No product cleared that structural target in both runs.

In the separate [shared inventory experiment on pushpins](SITE_AXIS_DAMAGE.md#multiple-radii-and-direction-uncertainty), trying several directions for a broken part raised structural Dice to 54.54% and 55.30%. This remains below the hybrid results in the table above.

A [separate check for blocked openings and stains](SITE_COMPACT_CORE.md#paired-replay-on-all-341-bags) narrowed four oversized screw-bag warnings per run in the shared inventory experiment. Its structural Dice reached only 4.98% and 5.54%. Most false-positive pixels still came from four or five broad warnings.

A [network trained on the two ends of healthy parts](SITE_BARE_ENDS.md) narrowed two more whole-bag warnings per run. Structural Dice reached 6.89% and 8.36% in this separate experiment. It still cannot tell which end lost its attachment.

The [angular gap experiment](SITE_ARC_GAP.md) corrected a whole-bag warning on a washer with a 102-pixel defect. Structural Dice reached 11.72% and 11.66% on the paired replay. One large warning and many missed defects remain.

[Searching beyond the original candidates](SITE_ARC_GAP.md#looking-beyond-the-original-candidates) located the last overlooked fragment behind a whole-bag warning. The separate inventory detector reached 17.56% and 18.39% structural Dice on bags. It still missed 47 and 46 of 82 damaged photos.

[Looking for larger versions of familiar parts](SITE_RADIAL_SCALE.md) recovered five previously missed defects per run. Direct thresholding reached 36.72% and 37.54% structural Dice on bags, ahead of the neural outline at 35.33% and 35.96%. Both still miss about half the damaged photos.

[Checking the expected package outline](SITE_RADIAL_SCALE.md#can-a-learned-outline-find-tears-missed-by-the-inventory) recovered another 15 damaged bags in each paired replay. Structural Dice reached 50.14% and 50.92% with statistical fitting and 49.80% and 49.69% with neural fitting. Neither reached the structural target.

[Learning to recognize and exclude familiar parts](SITE_INVENTORY_EDGES.md) exposed additional objects in nine and eight previously missed photos. The paired inventory replay reached 55.35% and 56.88% structural Dice on bags, with 18 complete misses in each run.

[A search for faint openings](SITE_INVENTORY_EDGES.md#a-faint-extra-opening) corrected one more large miss per run. The neural outline reached 58.33% and 60.03% structural Dice on bags, with 17 complete misses each. These are paired replays on the same benchmark.

The first fresh five-product run through the outline fallback, before the edge and faint opening checks, reached 89.287% logical, 67.344% structural and 87.024% combined Dice at seed 42. It missed 24 of 561 logical cases and 173 of 432 damaged cases, with 17 alarms on 575 healthy photos. The earlier shared predictor missed 220 damaged cases with 16 healthy alarms. This comparison includes the pushpin fragment correction.

## What did the inspector learn?

| Product | What a good example teaches | Example of a logical problem |
|---|---|---|
| Juice bottle | Which fruit picture goes with the liquid and where labels sit | A banana picture on orange juice |
| Breakfast box | Where ingredients belong and how much space they fill | Cereal among the fruit |
| Screw bag | Which parts and lengths belong together even when the pieces move | Two short screws when one should be long |
| Pushpins | Which positions usually hold a pin and what one pin looks like | An empty position or two pins in one place |
| Splicing connectors | Which wire positions at opposite ends go together | A wire reaches the wrong socket |

We train on good examples. People still design some checks, such as how to follow a wire. We also used mistakes on these test photos to guide development. An independent test on new photos is needed to measure how well this transfers.

[Learning foreground colors from the picture border](SITE_BORDER_LINK.md) enabled the separate shared inventory model to inspect connectors. After removing brightness and retaining a wider range of scores it reached 94.01 / 93.98% pooled logical Dice and 83.99 / 83.90% excluding 14 whole-image annotations. It missed 13 logical photos in each run.

[The shared predictor](SITE_INVENTORY_CHECK.md) reached 89.29 / 89.37% logical, 36.01 / 37.74% structural and 82.10 / 82.69% combined pooled Dice in two complete five-product runs. [Learning to recognize material exchanges and checking local patches](SITE_REGION_EXCHANGE.md) subsequently improved breakfast-box structural Dice to 75.40 / 68.92% and combined Dice to 84.08 / 80.23%. These are separate experiments from the complete hybrid results above.

## Learning whether distant parts belong together

[Predicting one region from the other](RECIPROCAL.md) replaced the distance rule that enabled bridge inspection. All five intact collections kept the same discovery decisions in three fits. The old rule accepted all ten deliberately shuffled connector collections. The new rule rejected all ten in every fit. This checks how the system chooses a strategy for a collection. The pixel scores below predate this change.

[Learning the size of each part](RECIPROCAL.md#can-the-relationship-locate-a-defect-on-one-photo) improved individual connector inspections in a separate experiment. It overlapped 50–52 of 108 logical defects, up from 31–32 at the initial size. Healthy alerts fell from ten to one. The coarse regions scored only 50.45–51.68% pooled logical Dice, so we kept them out of the main detector.

[Learning which positions correspond](RECIPROCAL.md#learning-which-positions-correspond) recovered 14–23 additional connector defects without additional healthy alerts in the separate experiment. It still missed 33–44 logical photos. The main detector remains unchanged.

[Predicting missing footprints and checking the space between parts](RECIPROCAL.md#predicting-the-footprint-of-an-absent-part) raised pooled logical Dice to 86.00–87.81% in the separate connector experiment. Mean Dice per logical photo was 53.42–59.93%. Most of the gain came from engineered localization rules. A neural predictor improved outlines on 12 missing-part photos compared with the average training mask. The main results below are unchanged.

[Predicting part size from the material between parts](RECIPROCAL.md#predicting-part-size-from-the-material-between-parts) improved 21 logical connector outlines in all three runs. Pooled Dice reached 89.43–91.24% and mean Dice per logical photo reached 61.66–68.14%. A linear predictor matched the neural masks exactly. These results belong to the separate connector experiment.

[Checking thin spans at full resolution](RECIPROCAL.md#small-interruptions-and-doubled-spans) recovered twelve more logical photos in the separate connector experiment. Mean logical Dice per photo rose to 71.57–78.04%. Healthy alarms stayed at one of 119. A range learned from healthy measurements slightly outperformed the neural classifier on this measure.

[Learning a correction for each end's tilt](RECIPROCAL.md#correcting-for-the-tilt-of-each-end) brought the separate connector experiment to 108/108 logical photos with some overlap and 82.63–82.65% mean logical Dice. The simpler controls covered 107. Without the full-image annotations the mean was only 80.05–80.07%. This does not change the main detector's scores.

[Locating a missing part from the free end](RECIPROCAL.md#locating-a-missing-part-from-the-free-end) improved all 12 missing-part photos in the separate connector experiment. Mean logical Dice reached 85.03–85.05% across 108 photos and 82.80–82.82% after excluding full-image annotations. An aligned copy of the remaining part gave almost the same improvement as the neural prediction.

[Tracing a connection with unfamiliar color](RECIPROCAL.md#tracing-a-visible-connection-with-unfamiliar-color) raised pooled structural Dice from 39.07–39.98% to 49.43–51.05% in the separate connector experiment. The grayscale classifier tightened six outlines. It recovered no complete misses. Healthy and logical predictions stayed unchanged.

[Learning to locate missing edge sections](RECIPROCAL.md#locating-missing-sections-along-a-part-edge) recovered 12 damaged connectors in all three runs of the separate experiment. Pooled structural Dice reached 56.35–58.12%. A simpler depth check recovered one or two more photos and scored slightly higher. Neither check changed healthy or logical predictions.

[Learning from partially visible cuts](RECIPROCAL.md#learning-from-partially-visible-cuts) recovered part of one more real connector defect than the depth control in each run. The separate experiment now overlaps 52 of 85 damaged photos with 56.26–58.44% pooled structural Dice. Simulated cuts were much easier. The main detector remains unchanged.

[Recognizing a visible part after its color changes](RECIPROCAL.md#recognizing-a-visible-part-after-its-color-changes) improved 12 connector outlines as a group. Pooled structural Dice reached 69.86–74.37% with the neural classifier and 70.58–73.56% with logistic regression. Both recovered the edited side in all 238 grayscale trials using the direct area check. The separate experiment still misses 33 of 85 damaged connectors.

[Learning to find loose objects between parts](RECIPROCAL.md#learning-to-find-loose-objects-between-parts) recovered three missed connector defects in all three runs without additional healthy alerts. The normalized network reached 71.16–75.66% pooled structural Dice. Mixed training with pixel calibration recovered a fourth defect and added a healthy alert in one run. This separate experiment still misses 29 of 85 damaged photos even with mixed training.

[Rechecking provisional pair warnings](RECIPROCAL.md#rechecking-provisional-pair-warnings) removed the remaining healthy alert from the separate connector experiment's normalized branch. The neural and linear checks agreed on the benchmark intervention. All 108 logical defects retained overlap, with 93.91% pooled logical Dice across three runs.

[Choosing the surplus part by position](RECIPROCAL.md#choosing-the-surplus-part-by-position) improved the outlines of two additional components. The normalized branch reached 79.46–82.66% pooled structural Dice, with overlap on 55 of 85 damaged photos and no alerts on 119 healthy photos. The main five-product scores remain unchanged.

[Calibrating outlines and checking attachments](RECIPROCAL.md#fresh-connector-evaluation) brought the separate connector experiment above all three pooled targets in fresh runs. The selected-column variant reached **93.91% logical, 85.43–85.69% structural and 93.47–93.48% combined Dice**. It had zero healthy alarms and 24–28 complete structural misses. Mean Dice per damaged photo was only 47.75–49.05%. Removing one large defect can bring structural Dice below 85%. This experiment has not replaced the main detector.

## Predicting missing positions from visible neighbors

[Learning where an absent item belongs](SITE_MISSING_ROLE.md) improved all eight changed logical boxes. Mean logical Dice per box rose to 85.67% and 85.52%. Neural completion predicted hidden centers more accurately. Using typical positions gave slightly better pooled localization. No structural or healthy prediction changed in the replay.

## Learning which positions are implicated in an inventory error

[Learning positions from unordered healthy groups](SITE_ROLE_MAP.md) narrowed three compartment warnings in each replay. Breakfast box logical Dice rose from 87.23% and 87.18% to 87.89% and 87.84%. The nearest-center control captured most of the gain. No structural or healthy prediction changed.

## Learning expected line contrast

[Comparing a narrow line with both sides](SITE_FURROW.md) recovered box 065 at 80.08% Dice in both starts. The neural predictor improved healthy contrast estimates. Both simpler controls matched the real outline. The replay left 27 and 29 of 432 damaged photos with no overlap. Mean Dice across all 993 defective photos reached 80.02% and 79.75%.

## Testing why small edits disappear

[Comparing training shapes and averaging widths](SITE_MIXED.md) recovered 58 and 44 of 102 artificial single marks where wide averaging missed all of them. The optional fallback preserved the previous real benchmark counts in both runs. It found no additional real defects.

## Learning to outline an individual dark mark

[Training on curved artificial marks](SITE_CURVED.md) recovered box 069 at 87.55% and 83.18% Dice. A brightness control missed it. Complete structural misses fell to 28 and 30 of 432 in the optional replay. The new stage alone missed every artificial round mark and its sensitivity to bent marks varied by training start.

## Learning how strong a second spot should be

[Inspecting moving components](SITE_INTERIOR.md) recovered breakfast box 071 in the shared detector at 65.62% Dice. All three predictors gave the same real outlines. The neural network found more artificial marks. In this optional replay complete structural misses fell to 29 and 31 of 432. Mean Dice per damaged box rose to 58.41% and 56.57%.

## Recovering a small dark mark

[Comparing local color and neural reconstruction](SITE_DARK_DETAIL.md) recovered connector 037 in both runs with 67.56% Dice. Requiring agreement avoided two different healthy pushpin alarms produced by the individual checks. The optional replay reduced complete structural misses to 30 and 32 of 432, with no change to logical masks or healthy alarms. Breakfast boxes still account for 16 and 20 misses.

## Applying the pair check to the shared detector

[Reviewing whole-part warnings](SITE_PAIR_REVIEW.md) removed the only healthy connector alarm in both five-product replays. Pooled structural Dice across products rose to 87.09% and 86.95%. All 15 targets still passed. No damaged-photo predictions changed. This optional comparison uses the standalone results below as its baseline. A smaller synthetic cut initially fooled the review in 66 of 238 trials. Checking the interior brightness preserved all 238 warnings on the repeated challenge.

## Standalone results after learning where surfaces appear

[Discovering exposed regions from healthy images](SITE_EXPOSURE.md) replaced the earlier landmark dependency for this check. It improved the outline on box 006 in both main runs. Complete misses stayed unchanged. Only breakfast boxes activated the check, and a third fit missed the smaller object on 019.

[Learning contrast on exposed surfaces](SITE_SURFACE_CONTRAST.md) recovered two breakfast boxes in both main replays. One of those two detections persisted with a different pair of network starts. No healthy or logical predictions changed. All 15 pooled targets still pass.

[Predicting local color and its variation](SITE_COLOR_PREDICTION.md) recovered the same bottle mark in five groups of training starts. The new stage raised no alarms on 575 healthy photos. The two main replays retained the same results on real photos. Mean Dice on simulated discoloration improved from 38.26% and 41.39% to 53.69% and 52.23%.

[Comparing small patches with their surroundings](SITE_COLOR_PAIR.md) recovered a missed mark on one bottle in both runs with 93.56% Dice. The neural check also prevented a false alarm on a healthy pushpin tray. A separate seed 13 check of this stage missed the bottle mark. All 15 pooled targets pass in the replay.

[Learning from color profiles across an edge](SITE_EDGE_PROFILE.md) improved mean Dice on 575 simulated strips to 66.47% and 57.39%. It recovered no additional real defects and introduced healthy warnings, so it remains a separate experiment.

[Calibrating pairs of edges](SITE_THREAD_CONFIDENCE.md) recovered part of one missed thin object in the second run. Mean structural Dice per damaged breakfast box reached **55.77% and 53.95%**. Healthy and logical predictions stayed unchanged.

[Learning the width and ends of thin objects](SITE_STRAND.md) improved two breakfast box outlines in both runs. Mean structural Dice per damaged box rose to **55.77% and 53.40%**. The number of complete misses stayed unchanged. All 15 pooled targets still pass in the replay.

[Learning which edges are unusual](SITE_THREAD.md#standalone-five-product-replay) recovered a thin object in breakfast box 043 with 83.82% Dice in both runs. The shared classifier also found it when trained on the other four products and calibrated on healthy boxes. Mean structural Dice per damaged box reached **55.18% and 52.89%**. No healthy or logical predictions changed. All 15 pooled targets still pass in the replay.

[Choosing how much to trust an edge](SITE_RECESS.md#choosing-how-much-to-trust-a-reconstructed-edge) used artificial cuts on healthy validation images to choose between fixed limits and continuous weights. On 138 healthy tray photos with simulated cuts the selected method found part of 88 and 84 cuts, up from 69 and 67. Real benchmark counts stayed unchanged.

[Reconstructing missing edge sections](SITE_RECESS.md) recovered a missed chip and reduced excess markings on another breakfast box. Mean structural Dice per damaged box reached **54.25% and 51.96%**. The procedure ran on all five products and found reliable edges on boxes and pushpin trays. Only two box predictions changed. All 15 pooled targets still pass in the replay.

[Finding a second patch with the same color change](SITE_CAST.md) improved the outline on breakfast box 022 from 74.46% Dice to 90.67% and 89.43%. Healthy validation error selected linear regression in the first run and a neural model in the second. All 15 pooled targets still pass in the replay. The complete miss counts stayed unchanged.

[Checking narrow reflections](SITE_GLINT.md) recovered a missed breakfast box in both runs with 74.46% Dice on that photo. Mean structural Dice per damaged box reached **52.83% and 50.49%**. The simpler length and contrast score matched the neural classifier. All 15 pooled targets still pass in the replay.

[Learning which wire warnings need completion](SITE_CONTACT.md#learning-which-warning-belongs-to-an-opening) replaced the area and overlap rules with a neural decision trained on healthy spans. It preserved all earlier outlines in both replays. On simulated examples from 60 healthy validation photos it recognized 114 and 115 of 120 incomplete tips and rejected all 480 alternatives in each run.

[Completing partial connection warnings](SITE_CONTACT.md#completing-a-partial-warning) improved three damaged connector outlines in seed 42 and five in seed 7. Mean structural Dice per damaged connector reached **67.96% and 67.62%**. All 15 pooled targets still pass. The number of complete misses stayed unchanged.

[Checking whether a wire is connected](SITE_CONTACT.md) recovered four damaged connectors in seed 42 and two in seed 7. Mean structural Dice per damaged connector reached **67.45% and 66.64%**. Both runs still pass all 15 pooled targets. Neither changed any healthy or logical predictions.

[Finding extra pieces of familiar material](SITE_SATELLITE.md) recovered a loose wire in both runs and part of a damaged housing in seed 7. Mean structural Dice per damaged connector rose to **64.35% and 65.06%**. All 15 pooled targets still pass. No healthy or logical predictions changed.

[Estimating shared component membership](SITE_OWNERSHIP.md) removed the fixed training radius for sampling pairs. The new method excluded 165 false positive pixels on box 056 in the first run. Mean structural Dice per damaged box reached **52.01% and 49.66%**. No other per-photo counts changed.

[Learning which marks belong together](SITE_AFFINITY.md) replaced the explicit spacing and surface checks for split warnings at inspection time. The learned alternative matched all earlier masks in both runs. Its training examples still encode a preference for separated marks on the same surface.

[Learning from simulated splits](SITE_SPLIT.md) recovered two damaged breakfast boxes per run. Mean structural Dice per damaged box rose to **51.98% and 49.66%**. The first run lost 0.0004 percentage point of pooled structural Dice on boxes. All 15 pooled targets still pass.

[Learning from shuffled patches](SITE_SHUFFLE.md) recovered two breakfast boxes and one connector in both runs. The same training procedure ran on all five products. Checking whether each patch would look ordinary elsewhere prevented false alarms on healthy pushpin trays. All 15 pooled targets still pass in both runs.

[Learning abrupt changes in position](SITE_STEP.md) recovered the last missed connector in both runs. Predictions now overlap all **561 logical defects** at least partially. Mean logical Dice per defective photo reached **85.66% and 85.44%**. No healthy or physical damage predictions changed.

[Checking for missing or misplaced ingredients](SITE_OMISSION.md) recovered six and seven breakfast boxes. At that stage both runs overlapped the marked problem in 560 of 561 logical photos. Across all five products, mean logical Dice per defective photo reached 85.51% and 85.29%. Healthy false alarms stayed at 12 and 8 of 575.

[Learning which colors appear together](SITE_NEIGHBOR.md) recovered three damaged connectors in seed 42 and two in seed 7. Mean structural Dice per damaged connector reached **62.81% and 63.33%**. The same procedure ran on all five products. Only connectors improved. All healthy and logical predictions stayed unchanged.

[Learning from synthetic surface marks](SITE_SCAR.md) recovered one previously missed patch of damaged produce in both runs. Mean structural Dice per damaged breakfast box rose to **49.23% and 46.45%**. No healthy or logical predictions changed.

[Choosing the missing end](SITE_DIRECTION.md) improved two damaged bags per run. Both standalone replays now pass **15 of 15 pooled targets**. Mean structural Dice per damaged bag rose to **80.11% and 80.93%**. A simple brightness comparison chose the same end as the neural network on both examples. Removing a single photo can still put structural Dice below 85% on screw bags.

[Finding damaged plastic around an opening](SITE_CREASE.md) improved 11 bags in the first run and nine in the second. Two and three outlines worsened. Mean structural Dice per damaged bag reached **79.41% and 80.23%**. No healthy or logical predictions changed.

[Learning from tinted cutouts](SITE_TINTED.md) improved the outlines of two foreign parts in each run. Mean structural Dice per damaged screw bag reached **78.30% and 79.13%**. The detector needs a starting warning, so the number of complete misses stayed unchanged.

[Distinguishing bent rims from reflections](SITE_BEND_RIM.md) improved three damaged screw bags per run. Complete physical misses fell to **2 and 1 of 82**. Mean structural Dice per damaged bag rose to **77.54% and 78.19%**. Healthy and logical masks stayed unchanged.

[Learning the spacing of repeating details](SITE_PITCH.md) recovered three damaged screw bags per run without changing any healthy or logical predictions. Complete physical misses fell from 7 to 4 and from 6 to 3 out of 82. Mean structural Dice per damaged bag reached **74.82% and 75.47%**.

[Measuring short parts from the visible shaft](SITE_SHORTFALL.md) recovered the remaining logical misses on screw bags. Both runs now overlap the defect in all 137 logical bags. Mean logical Dice per bag reached **87.20% and 86.21%**. Across all five products, 7 and 8 of 561 logical photos still had no overlap.

[Rechecking length warnings](SITE_RECHECK.md) reduced false alarms on healthy screw bags from 11 and 12 to **4 and 2**. All logical defect masks stayed unchanged. The second run also recovered a missed foreign object.

[Completing partial outlines](SITE_COMPLETION.md) raised structural Dice on screw bags from 79.70% and 77.92% to **80.03% and 78.27%**. The combined repair improved six of seven changed bags in the first run and all seven in the second. The number of complete misses stayed unchanged.

[Rechecking both directions](SITE_TWIN.md#rechecking-both-directions) recovered two logical misses per run. Mean logical Dice per bag reached **82.89% and 82.84%**. The earlier [length and inventory check](SITE_TWIN.md) raised mean logical Dice per bag from 71.70% and 72.11% to **81.63% and 81.60%**. The [shaft and packaging check](SITE_CONFLICT.md) improved seven damaged bags and reduced complete misses to 7 of 82 in each run. The [hole and rim check](SITE_RECENTER.md) had recovered two damaged bags and cleared two healthy alarms. The [widened end check](SITE_TERMINAL.md) had recovered two missed screw heads. The [material boundary experiment](SITE_BLEND.md) improved liquid outlines on 12 bottles in both runs. The [orientation and print check](SITE_IMPRINT.md) had already reduced complete physical misses from 15 to 4 of 94 damaged bottles. Each pair shows seeds 42 and 7 on the same photos.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Target | >80 | >85 | >80 |
| Juice bottle | 83.34 / 83.46 | 86.07 / 86.31 | 83.78 / 83.85 |
| Breakfast box | 87.23 / 87.18 | 87.35 / 87.09 | 87.34 / 87.22 |
| Screw bag | 94.81 / 94.76 | 85.15 / 85.78 | 94.63 / 94.59 |
| Pushpins | 92.00 / 92.00 | 85.33 / 85.22 | 91.90 / 91.90 |
| Splicing connectors | 94.10 / 94.05 | 87.73 / 87.01 | 93.81 / 93.74 |
| All photos | 91.04 / 91.03 | 86.97 / 86.82 | 90.68 / 90.64 |

Giving every damaged photo equal weight reduces overall structural Dice to 72.00% and 71.67%. The detector completely missed 31 and 33 of 432 damaged photos, including 16 and 20 of 90 breakfast boxes. The replay uses cached earlier predictions. A [fresh fit through surface discovery](SITE_EXPOSURE.md#fresh-five-product-verification) reproduced the pixel counts on all 1,568 photos in both seeds at `f456a2c`. This check predates the neural pair discovery change. The standalone detector still includes engineered checks. The stronger hybrid results and earlier experiments below describe different configurations.

### How much does one photo matter?

For each product we removed one healthy or physically damaged photo at a time and recomputed pooled structural Dice without retraining. The middle column gives the lowest resulting score. The final column counts how many single removals brought Dice to 85% or below. Each pair follows the same seed order as above.

| Product | Lowest structural Dice (%) | Removals that missed the target |
|---|---:|---:|
| Juice bottle | 85.28 / 85.55 | 0 / 0 |
| Breakfast box | 86.72 / 86.42 | 0 / 0 |
| Screw bag | 84.16 / 84.84 | 8 / 1 |
| Pushpins | 84.94 / 84.83 | 3 / 9 |
| Splicing connectors | 86.99 / 86.23 | 0 / 0 |

Screw bags and pushpins are sensitive to individual photos. A different concern is complete misses. Breakfast boxes and connectors together account for 26 of 31 and 29 of 33 missed physical defects. Improving those two groups would help the most photos if we could recover the same fraction of misses in each group.

## Experimental history

[Verifying extra components](SITE_RANK.md) and [checking the direction of each part](SITE_STEM.md) recovered the last complete logical misses in screw bags. Both runs now overlap the marked region on all 561 logical photos. Even a small overlap counts here. Mean logical Dice per photo was 85.70% and 85.96% across the five products. Each product exceeded 80% on that measure in both runs. Of the 561 individual logical photos, 457 and 467 exceeded 80% Dice. No logical photo fell below 50% Dice in either run.

[Learning to outline faint reflections](SITE_GLAZE.md) recovered four more physical defects in breakfast boxes in both runs. Mean structural Dice per damaged box rose to 46.61% and 50.06%. No additional healthy photos triggered alarms.

[Looking for thin objects against rough texture](SITE_FILAMENT.md) recovered two more damaged boxes. Mean structural Dice per damaged box reached 48.31% and 51.76%. The unrestricted check also flagged a healthy pushpin tray. The first version therefore skipped inventory routes.

[A shared neural classifier](SITE_THREAD.md) now checks all five products without those exclusions. It found both thin objects even when trained on the other four categories, using healthy box photos for local calibration. Fitting the outline to several edges raised mean structural Dice per damaged box to 48.47% and 51.92%. Complete misses stayed unchanged.

[Following the wires and learning local color loss](SITE_FADE.md) reduced complete physical misses on connectors from 16 and 15 to six in both runs. Mean Dice per damaged connector rose from 58.54% and 57.69% to 66.53% and 64.92%. No additional healthy products triggered alarms.

[Learning the shape of a shortage](SITE_SHRINK.md) improved four logical breakfast-box outlines from below 44% Dice to above 85% in both runs. The network learned to distinguish a smaller pile from food missing on just one side. It changed no other predictions.

[Verifying extra objects against healthy examples](SITE_CROWD.md) separated four touching fruits on breakfast box 068. Both runs now score above 94% Dice on that photo. The appearance check kept the detector from counting a small ball as fruit.

[Learning where patches belong](SITE_SPILL.md) improved three logical outlines and one physical outline. Both upstream runs use the same pair of classifiers for this review. The number of logical photos scoring below 50% Dice fell from nine and six to six and four.

[Learning how wide the wire normally looks along its length](SITE_DOUBLE.md) brought two connector outlines above 94% Dice in both runs. At that stage four and three logical photos scored below 50% across the five products.

[Predicting one connector end from the other](SITE_FLANK.md) improved all eight warnings for mismatched support sizes. A neural network and a nearest example comparison produced identical counts. At that point three and two logical photos scored below 50%.

[Identifying displaced components by their appearance](SITE_PANEL.md) improved 19 of 20 revised bottle outlines in both runs. The remaining logical outlines below 50% were all in screw bags.

[Rechecking uncertain directions and short pairs](SITE_RETRY_AXIS.md) improved three logical bag outlines in each run, bringing the last cases above 50%. The physical damage results stayed unchanged.

[Reconstructing normal color and texture](SITE_MANIFOLD.md) recovered four and three previously missed damaged breakfast boxes. Both runs share the same selected center detector and four surface networks. Four other network starts recovered the same photos.

[Learning to spot missing print](SITE_GLYPH.md) recovered six bottle photos with missing characters in both runs. The second run also found small portions of two tears. No other product predictions changed.

[Learning where nearby damage ends](SITE_FRINGE.md) recovered one and five more physical defects on bottles. Adding healthy examples along simulated damage boundaries improved both neural runs. A simple color check still produced slightly tighter outlines on average.

[Predicting local appearance from surrounding patches](SITE_SURROUND.md) recovered three and four previously missed damaged boxes. Another pair of networks recovered the same photos. One outline covered only 99 of 1,169 marked pixels.

[Learning when to trust a component warning](SITE_TRUST.md) replaced the fixed confidence cutoff in the preceding experiment. It recovered a portion of one additional damaged box in the first run. The second run already had a warning there. A separate set of four surface training starts lost the extra recovery.

[Comparing outlines at the same location](SITE_ZONE.md) kept the recovery on 065 when any one of four pairs was removed. It recovered a portion of two more boxes in the first run and one in the second. Both new detections depended on the pair trained with seeds 17 and 23.

[Learning translucent surface changes and plausible component locations](SITE_FILM.md) improved four damaged box outlines in both runs. Box 013 rose from 5.06% to 92.22% Dice in the first run. Complete misses stayed unchanged.

[Learning when surface predictions agree](SITE_QUORUM.md) kept the earlier warning on box 021 and improved the outlines on 046 and 053. The new review uses four surface networks and a separate network trained on simulated changes. The counts of complete misses stayed unchanged.

[Checking short breaks in moving parts](SITE_NOTCH.md) recovered portions of two damaged screw bags in both runs. The smaller break reached 74.21% Dice. The larger one remains poorly outlined at about 26%. No other predictions changed.

[Learning how far a broken rim has bent](SITE_SHEAR.md) raised the larger outline to 52.42% and 53.71% Dice. Two additional training starts reproduced the improvement with the same check for bright material inside the opening.

[Learning which side has bent](SITE_FLEX.md) replaced the brightness check. The larger break reached 56.15% and 53.71% Dice. A fixed extension covered more of this particular bend, while learning the length performed better on simulated bends of varying sizes.

[Learning when to count and when positions matter](SITE_SPACING.md) replaced two 95% rules in the shared selector. With 16 healthy validation photos sampled per product, the full-data count decision held in 250 of 250 subsets at each of four training starts, up from 217. All five full-data routes and their parameters matched. The pixel scores below are from the preceding localization audit.

[Learning from missing and extra peaks](SITE_RECOUNT.md) made the count decision more stable when a component was hard to see. With local blur on 20% of healthy screw-bag validation photos the network retained four compact parts in 40 of 40 trials, up from five. A fixed strength cutoff with a majority vote also passed all 40. Full-data route choices and their parameters matched on all five products.

[Learning the size of recurring parts](SITE_ZOOM.md) reduced average center drift across four image sizes from 4.78 to 2.94 pixels on pushpin trays and from 1.98 to 1.82 on bags. Two bag sizes got worse and some tray assignments still moved a long way. This measures consistency on healthy photos.

[Aligning expected positions with the tray](SITE_POSE.md) raised pushpin logical Dice from 91.99% in both runs to 92.69% and 92.72%. The tray can shift as a whole even when each pin is correctly placed. A conventional alignment method scored about as well.

[Comparing dark spots with healthy component centers](SITE_PIT.md) recovered two damaged breakfast boxes in the first run and one in the second. Both runs now outline the two dark regions on box 071 at 69.38% Dice. No extra healthy photos triggered warnings.

[Learning whether two dark spots are separate](SITE_VALLEY.md) replaced a fixed distance rule in an experimental version of the spot review. When each product was left out of training, the network classified simulated shapes on its healthy images with 78.50% accuracy across all decisions, up from 74.70% using the strongest brightness difference.

[Learning dark spot boundaries](SITE_BASIN.md) raised Dice on damaged box 060 from 73.29% to 84.86% in the first run. On 071 it rose from 69.38% to 74.00% in both runs. The new outline on 071 included less healthy material but also missed more damaged pixels.

[Aligning and checking the ends of a connection](SITE_TAB.md) recovered three damaged connectors in each run, cutting complete misses from six to three out of 85. Checking only consistently colored regions avoided two extra false alarms. A statistical check on those regions found the same cases as the neural alarm.

[Learning where extra material appears](SITE_GLASS.md) recovered two more damaged connectors without adding any healthy alarms. Both runs now miss one of 85 damaged connectors. A simpler statistical check recovered the same photos with less accurate outlines.

[Learning bends that turn back](SITE_SWEEP.md) recovered the last completely missed physical defect on a pushpin tray in both main runs. The new outline covered 160 of 170 marked pixels. No other predictions changed.

[Learning where the bend begins](SITE_RIBBON.md) replaced the rule that drew an outline along the whole tip. Dice on tray 067 rose from 77.48% to 82.29% and 78.84%. The learned outlines included fewer healthy pixels but missed more damaged pixels. No other final masks changed.

[Tracking component centers with a shared network](SITE_BEACON.md) reduced average position errors after simulated camera motion on healthy bags and trays. Tray counting Dice improved in one training run and declined in the other. The first run also added healthy alarms. That version kept the previous reference positions.

[Relearning the layout and the normal area of each site](SITE_REBASE.md) raised pushpin logical Dice from 92.69% and 92.72% to 93.18% and 93.54%. It changed 78 logical outlines in each run, improving 45 and 54 of them. The full detector retained its existing healthy alarms. No other product changed.

[Replaying small changes in training centers](SITE_STABLE.md) reproduced the difference between two earlier counting experiments. An optional training mode kept all center targets identical under two OpenCV optimization settings. It passed all 15 pooled thresholds but reduced pushpin logical Dice slightly, so the scores below retain the current training method.

[Learning the outer boundary of packaging](SITE_SILHOUETTE.md) recovered a missed chip on breakfast box 001 and reduced excess highlighting on 002. Both runs changed only these two photos. Comparing directly with the healthy outline found the same defects and gave nearly identical pooled scores.

[Measuring how far material extends from learned centers](SITE_EXCESS.md) recovered loose peel on breakfast box 017 and improved the outline on 010. Both runs changed only these two photos.

[Learning the shape around a component center](SITE_OCCUPANCY.md) replaced the distance check. Predicting material from both direction and position reduced healthy validation error by about 9% relative to distance alone. Two peel outlines improved in both runs. The second run also gained on box 008 and lost precision on 016.

[Testing one relationship network across five products](SITE_AGREEMENT.md) showed that training on misplaced patches as well as swaps improved localization on all five held-out products. The network beat a simple visual distance check on bags and pushpins in both runs. The distance check won overall, so this experiment leaves the Dice results below unchanged.

[Correcting camera changes](SITE_FIXTURE.md) stabilized healthy measurements but gave inconsistent results on real defects. [Choosing healthy references by distant appearance](SITE_RERANK.md) raised average recall across 561 logical photos from 35.70% to 37.29% when inspecting the same 26 of 256 cells. Neural scoring helped most on freely moving parts. These separate experiments do not change the full detector.

[Learning which regions predict each other](SITE_ATTENTION.md) raised healthy reference agreement from 69.24% with correlation to 70.69% and 70.67% with the network. The gain held on all five excluded products. Real logical recall at a fixed area remained lower than equal weighting, so the main detector is unchanged.

[Training with groups of changed cells](SITE_GROUPED.md) improved recovery of a hidden healthy comparison on all five products. Fixed-area recall on real logical defects rose from 35.39% and 35.22% to 36.57% and 36.27%. Shuffling the learned relationships gave similar real recall and equal weighting reached 37.32%. This experiment leaves the main detector unchanged.

[Training a shared network to outline changed regions](SITE_SEGMENT.md) improved combined Dice over the local network from 29.30% and 30.13% to 34.24% and 33.25%. It missed more defects completely, especially on screw bags. This standalone experiment remains separate from the hybrid results below.

[Learning one-to-one matches between mobile parts](SITE_CORRESPOND.md) raised standalone logical Dice from 33.80% and 33.02% to 51.82% and 52.13%. Structural Dice fell to 25.70% and 24.29%. Only bags qualified for the new branch. The hybrid results below are unchanged.

[Rechecking weak parts](SITE_REMNANT.md) raised standalone structural Dice to 31.66% and 29.50% while preserving logical miss counts. Adding learned color evidence raised structural Dice to 32.26% and 30.21% but increased healthy alarms from 32 and 30 to 62 and 51. The table below still describes the stronger hybrid system.

[Learning occupancy and detecting erased structure](SITE_STATIONARY_REVIEW.md) raised standalone logical Dice to 59.98% and 60.48%, structural Dice to 33.30% and 31.40%, and combined Dice to 57.35% and 57.43%. Both runs flagged 24 healthy products. All 91 logical tray defects had overlap, including after retraining on rotated images. The hybrid results below remain unchanged.

[Checking lengths of mobile parts](SITE_SPAN_PARTNER.md) reduced standalone logical misses on bags from 86 and 84 to eight and six. Matching both parts jointly outperformed neural partner regression. Five-product logical Dice reached 63.78% and 63.96%, with 33 and 34 healthy alarms. The stronger hybrid scores below are unchanged.

[Predicting opposite attachments from image patches](SITE_CROSS_PATCH.md) and checking for absent or unusually short assemblies reduced standalone connector logical misses to 15 and 14. Five-product logical Dice reached 75.66% and 76.10%. The whole-photo rule accounted for much of the pooled gain. The neural position check recovered 24 logical defects per run and performed similarly to the correspondence table. The hybrid results below remain unchanged.

[Checking the contents of learned regions](SITE_REGION_PRESENCE.md) reduced standalone logical misses to 53 and 50. Existing region checks achieved 79.77% and 80.05% pooled logical Dice. The shared patch classifier still trails that comparison. A separate mixture experiment recovered 11 and 10 substitutions with extra healthy alarms and is excluded from those totals. The hybrid results below remain unchanged.

[Learning when to narrow a compartment warning](SITE_REGION_MIXTURE.md) and checking for ingredient shortages and surpluses brought standalone logical Dice to 81.25% and 81.55%. Complete logical misses fell to 47 and 43 without additional healthy alarms. Structural Dice was 41.99% and 41.96%, with 248 complete misses in each run. These figures describe a separate experiment from the hybrid results below.

[Learning how far a color change extends](SITE_FIELD.md) raised standalone bottle logical Dice from 72.23% and 72.24% to 78.12% and 78.11%. Across five products, logical Dice reached 82.33% and 82.63%, structural Dice 43.49% and 43.46%, and combined Dice 77.20% and 77.30%. Healthy alarms stayed at 34 and 35. The hybrid results below are unchanged.

[Checking the contents of a moving part](SITE_INSET.md) recovered all 11 missed logical bottle photos and 23 and 26 damaged bottles. Standalone bottle logical Dice reached 83.32% and 83.46%, with combined Dice of 81.90% and 81.96%. Five-product combined Dice rose to 78.75% and 78.61%. Healthy alarms stayed unchanged. The table below describes the separate hybrid detector.

[Learning the available space for missing parts](SITE_ENCLOSURE.md) raised standalone screw-bag logical Dice to 93.22% and 92.89%. Across five products the standalone detector now scores 88.29% and 88.39% logical Dice, 50.84% and 51.26% structural Dice, and 83.95% and 84.16% combined Dice. It still misses 217 and 216 damaged photos.

[Learning the mix of recurring items](SITE_ASSORTMENT.md) raised standalone breakfast-box logical Dice to 83.87% and 82.85%. A [missing part check](SITE_DEFICIT_REVIEW.md) then raised the first result to 80.84%. All five products now exceed 80% pooled logical Dice in both runs. Across products, standalone logical Dice reached 89.53% and 89.24%, combined Dice reached 85.04% and 84.90%, and physical predictions stayed unchanged.

[Learning local texture](SITE_TILE_TEXTURE.md) recovered five damaged boxes per run and narrowed several oversized warnings. Standalone structural Dice reached 56.81% and 57.07% across all five products, with combined Dice of 86.23% and 86.02%. Logical and healthy predictions stayed unchanged.

[Checking the order of neighboring materials](SITE_INTERLEAVING.md) improved five mixed-box outlines. All five standalone products now exceed 80% pooled logical and combined Dice in both runs. Breakfast-box combined Dice is sensitive to individual photos at 80.32% and 80.02%. Structural Dice reached 61.82% and 61.93% across products. No product meets the standalone structural target yet.

[Checking texture relative to each moving component](SITE_RADIAL_TEXTURE.md) raised standalone breakfast-box structural Dice to 78.78% and 79.90%. Combined Dice on boxes now stays above 80% after dropping any one photo. Across five products, standalone logical Dice reached 89.69% and 89.40%, structural Dice 67.45% and 66.75%, and combined Dice 87.57% and 87.21%. Both runs still missed 210 damaged photos.

[Rechecking component centers](SITE_CENTER_REVIEW.md) recovered 14 and 12 small physical defects in breakfast boxes. Standalone structural Dice reached 67.63% and 66.97% across all products. Complete physical misses fell to 196 and 198.

[Checking local color and contrast](SITE_MATERIAL_RANGE.md) narrowed three oversized warnings per run. Standalone breakfast-box structural Dice reached 82.78% and 84.00%.

[Checking local support for coarse predictions](SITE_FINE_SUPPORT.md) raised standalone breakfast-box structural Dice to 86.20% and 85.82% in replay. The five-product results reached 89.90% and 89.57% logical Dice, 88.27% and 87.86% combined Dice and 72.42% and 71.29% structural Dice. Four products remain below 85% structural Dice. A fresh five-product run reproduced the per-image counts for all 1,568 photos under both seeds through this stage.

[Checking visible wires and damaged supports](SITE_VISIBLE_LINK.md) improved standalone connector structural Dice to 69.14% and 68.11% in replay. Across five products, structural Dice reached 76.00% and 74.82%. The standalone pipeline still passes 11 of 15 pooled targets.

[Learning the exterior of an enclosure](SITE_EXTERIOR.md) recovered seven previously missed torn bags in both runs. Standalone screw-bag structural Dice rose to 16.28% and 15.53%. Across all five products the replay reached 76.12% and 74.95% structural Dice, with 11 of 15 targets met.

[Learning changes in component size](SITE_RING_SCALE.md) raised standalone screw-bag structural Dice to 34.12% and 30.99%. Five-product structural Dice reached 77.49% and 76.31% in replay. Four products remain below 85% structural Dice.

[Separating glare from component warnings](SITE_GRID_EVIDENCE.md) raised standalone screw-bag structural Dice to 49.39% and 49.26% and five-product structural Dice to 79.16% and 78.70% in replay. The standalone system meets 11 of the 15 pooled targets.

[Learning missing rim sections](SITE_RIM_GAP.md) recovered seven damaged bags in both runs. Standalone screw-bag structural Dice reached 51.73% and 51.45%. The five-product replay reached 79.32% and 78.85% structural Dice, with 11 of 15 pooled targets met.

[Reconstructing missing sections of repeated parts](SITE_DIRECTED.md) recovered 45 of 48 previously missed damaged pushpin photos in both runs. Standalone pushpin structural Dice reached 59.48% and 59.66%. The five-product replay reached 79.48% and 79.02% structural Dice, with 11 of 15 targets met.

[Separating foreign objects from familiar parts](SITE_REMAINDER.md) recovered the last three missed pushpin defects in both runs. Standalone pushpin structural Dice reached 85.33% and 85.22%. The five-product replay passed 12 of 15 pooled targets.

[Checking which component type is overrepresented](SITE_SURPLUS.md) improved standalone screw-bag structural Dice to 55.85% and 55.44%. The five-product replay reached 80.22% and 79.75% structural Dice. Both runs still passed 12 of 15 targets.

[Learning from faint artificial insertions](SITE_WAVE.md) recovered three and five missed screw-bag defects. Standalone screw-bag structural Dice rose to 58.33% and 58.65%. The five-product replay reached 80.33% and 79.90% structural Dice, with 12 of 15 targets met.

[Learning smooth strips](SITE_STRIP.md) raised standalone screw-bag structural Dice to 63.15% and 62.63%. The five-product replay reached 80.58% and 80.10% structural Dice, with 12 of 15 targets met. An end-to-end run confirmed all per-photo counts through the earlier [rim checkpoint](SITE_RIM_GAP.md).

[Reconstructing torn edges](SITE_INDENT.md) recovered three and two missed screw-bag defects. Standalone screw-bag structural Dice reached 66.81% and 65.39%. The five-product replay reached 80.77% and 80.25% structural Dice, with 12 of 15 targets met.

[Learning foreground texture from healthy inventory masks](SITE_DEBRIS.md) recovered two logical misses in each run and four and two structural misses on screw bags. Standalone screw-bag structural Dice reached 69.56% and 67.22%. The five-product replay reached 80.90% and 80.34% structural Dice, with 12 of 15 targets met.

[Separating color changes from whole components](SITE_CHROMA.md) improved standalone screw-bag structural Dice to 74.74% and 73.37%. The five-product replay reached 81.22% and 80.74% structural Dice, with 12 of 15 targets met.

[Learning which end is missing](SITE_ROD.md) removed one false warning on a screw while keeping all correct pixels. Standalone screw-bag structural Dice reached 75.07% and 73.68%. Forcing a decision introduced two complete misses, so uncertain cases retain both warnings.

[Rechecking link continuity](SITE_CONTINUITY.md) reduced healthy connector alarms from nine to one in both runs. Connector structural Dice reached 77.49% and 75.13%. The detector still completely missed 42 and 41 of 85 damaged connectors. Across five products, the standalone replay reached 82.28% and 81.69% structural Dice and passed 12 of 15 targets.

[Learning local wire damage and measuring gaps](SITE_WIRE_REVIEW.md) reduced connector logical misses to four in both runs and structural misses to 24 and 21. Mean logical Dice across all five products reached 80.33% and 80.30%. Structural Dice on connectors reached 79.04% and 78.49%. A fresh five-product run reproduced the earlier [strip checkpoint](SITE_STRIP.md) counts. The newer figures use replay.

[Checking connector housings](SITE_HOUSING.md) raised standalone connector structural Dice to 86.33% and 85.67%. Both replays now pass 13 of 15 pooled targets. The second run drops to 84.77% without one large defect. Juice bottles and screw bags still fall short on structural Dice. The separate hybrid results follow.

Each pair gives seeds 42 and 7. Pooled Dice includes false positives on normal photographs.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Logical misses | Structural misses |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 87.59 / 87.53 | 86.08 / 86.29 | 87.40 / 87.37 | 0 / 0 | 2 / 1 |
| Breakfast box | 90.07 / 90.00 | 89.00 / 88.46 | 89.86 / 89.73 | 0 / 0 | 12 / 10 |
| Screw bag | 85.35 / 85.38 | 85.73 / 85.45 | 85.36 / 85.38 | 0 / 0 | 4 / 4 |
| Pushpins | 93.18 / 93.54 | 85.32 / 85.54 | 93.06 / 93.42 | 0 / 0 | 0 / 0 |
| Splicing connectors | 94.86 / 94.85 | 86.79 / 85.97 | 94.45 / 94.40 | 0 / 0 | 1 / 1 |
| All products | 89.53 / 89.54 | 87.92 / 87.53 | 89.38 / 89.37 | 0 / 0 of 561 | 19 / 16 of 432 |

Both runs passed all 15 pooled thresholds and each flagged 9 of 575 healthy products. Mean Dice per damaged photo was 73.45% and 73.65%. The biggest physical weakness remains breakfast boxes. When any single photograph was removed, 13 of 15 targets held in the first run and 14 in the second. Screw bags remained sensitive to this check in both runs and pushpins in the first. The audit checks source annotation areas and archived counts. Earlier experiments informed model choices and a blind test remains necessary.

### What happens if every defective photo counts equally?

Dice measures how closely the highlighted area matches the marked problem. The pooled scores above give large defects more influence. Below we score each defective photo separately, then average the scores. A complete miss gets zero. Both runs use the same test photos.

| Product | Mean logical Dice (%) | Mean structural Dice (%) | Mean across defective photos (%) |
|---|---:|---:|---:|
| Juice bottle | 85.60 / 85.52 | 78.17 / 78.66 | 82.64 / 82.79 |
| Breakfast box | 86.98 / 87.01 | 62.54 / 64.08 | 74.26 / 75.08 |
| Screw bag | 82.88 / 83.54 | 76.89 / 76.86 | 80.64 / 81.04 |
| Pushpins | 88.49 / 89.23 | 79.76 / 80.42 | 84.38 / 85.08 |
| Splicing connectors | 86.08 / 86.03 | 70.45 / 68.68 | 79.20 / 78.39 |
| All products | 85.70 / 85.96 | 73.45 / 73.65 | 80.37 / 80.60 |

Breakfast boxes show why both views matter. The two runs scored 89.00% and 88.46% on pooled damage pixels but missed the marked area entirely on 12 and 10 of the 90 damaged boxes, respectively.

### How the recent results changed

The [five-product audit](SITE_AUDIT.md) reports 15 of 15 pooled targets in both runs. Each run still missed 76 of 432 physical defects. The audit includes per-image scores and the effect of removing one photograph at a time.

[Checking for missing texture](SITE_COVER.md) then reduced complete physical misses to 73 and 74 of 432 without adding healthy alarms. Both runs retained all 15 pooled targets.

[Inspecting individual component surfaces](SITE_BRUISE.md) recovered four and six more damaged boxes. Physical misses fell to 69 and 68 of 432. Both runs passed all 15 pooled targets, with nine false alarms among 575 healthy products.

[Checking thin cracks and irregular surfaces](SITE_RECOVER.md) gave some correct overlap on all 83 logical breakfast-box photos in each run. Both runs still missed 65 physical defects across the five products.

[Comparing hidden surface features](SITE_FLECK.md) reduced physical misses to 64 and 63 of 432. The mean structural Dice per damaged box increased to 43.57% and 47.03%.

[Rechecking faint connections](SITE_RETRY.md) recovered the last four complete logical misses on connectors. At that stage five and four screw bags remained. The latest inventory and alignment checks recovered these cases.

## Earlier hybrid results across all five products

Dice measures how closely the highlighted area matches the marked defect. A perfect match scores 100%. The first three columns pool pixels across photographs, giving large defects more influence. The fourth gives each physically damaged photo equal weight. A complete miss means the prediction covered none of the marked damage.

| Product | Logical Dice | Structural Dice | Combined Dice | Mean structural Dice per damaged photo | Complete physical misses |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 86.24% | 85.17% | 86.16% | 69.91% | 8/94 |
| Breakfast box | 86.70% | 87.81% | 87.01% | 51.69% | 27/90 |
| Screw bag | 96.65% | 85.04% | 96.42% | 77.31% | 4/82 |
| Pushpins | 88.21% | 85.23% | 88.17% | 79.68% | 0/81 |
| Splicing connectors | 94.14% | 85.89% | 93.73% | 60.68% | 13/85 |
| All five | 91.54% | 86.84% | 91.12% | 67.53% | 52/432 |

These are the [material context replay](RING_EXCHANGE.md) results for the fresh screw-bag group, reflection set B and material starts 42 and 7. Both material training pairs corrected a misplaced warning on breakfast box 039 and passed all 15 pooled targets. Applying this correction across all routes degraded localization. Every logical case had some overlap, with an average Dice of 84.79% per logical photo. The system raised alarms on 12 of 575 good products.

Breakfast boxes and connectors account for 40 of the 52 complete physical misses. Screw bags cleared the structural target by just 0.04 percentage points and earlier training repeats often fell below it. The system still uses hand-designed checks alongside learned models. Test failures guided development, so a blind evaluation remains necessary.

## How much can the newer detector learn on its own?

[Learning which wire positions go together](BRIDGE.md) reduced complete logical misses on connectors from 51 to 13 and from 55 to 13. [Learning the liquid boundary](LAYER_EXTENT.md) then raised bottle logical Dice from 72.20% and 71.70% to 82.33% and 81.40% without additional alarms on good bottles.

[Learning the usual mix of objects and identifying misplaced material](INTRUDER.md) raised breakfast-box logical Dice above 80% at both seeds. All five products now meet the logical target individually.

[Comparing tracked patches with normal appearances](TRACK_RESIDUAL.md) raised combined bottle Dice above 85% and reduced complete physical misses to 23 of 94 at both seeds.

[Learning whether ingredients have mixed or moved](DISPERSION.md) raised combined breakfast-box Dice above 80% at both seeds. All five products now clear the logical and combined targets individually. [Checking for material outside the usual parts](REMNANT.md) improved screw-bag structural Dice from 6.98% and 5.27% to 26.32% and 16.53%.

[Learning which colours are unusual](COLOUR_SUPPORT.md) recovered 57 and 55 completely missed physical defects without adding good-photo alarms.

[Learning where an object should extend](SLOT_SURFACE.md) reduced complete physical misses on pushpins from 50 to 9 and from 45 to 7.

[Learning connector surfaces and following the wire](BRIDGE_SURFACE.md) brought connector structural Dice above 85% at both starts. It still misses 24 and 21 of 85 physically damaged connectors.

[Learning surface variation within compartments](REGION_SURFACE.md) recovered six and seven missed physical defects on breakfast boxes. At this stage the newer detector met 12 of 15 pooled targets. At seed 7, clearing one large false alarm on a good box was decisive for passing the structural target.

[Learning which lengths belong together](MOBILE_EXTENT.md) reduced complete logical misses on screw bags from 67 and 72 to 22 and 20. Both runs retained all previously overlapping logical predictions.

[Checking broken and extra compact parts](MOTIF_DAMAGE.md) reduced logical misses on bags to 13 and 14. At that stage both runs still missed half of the 82 damaged bags.

[Reconstructing missing foreground](STABLE_OUTLINE.md) recovered nine damaged bags in each run, leaving 32 complete misses.

[Learning which edges belong to familiar parts](MOBILE_RESIDUE.md) recovered another 11 and 12 damaged bags without new alarms on good bags.

[Comparing the lengths of possible duplicates and narrowing colour warnings](MOBILE_AGREEMENT.md) reduced logical misses on bags to 9 and 11. Two better outlines raised structural Dice on bags by 6.25 and 4.76 percentage points. Neither correction reduced physical misses.

[Learning texture from artificial insertions](MOBILE_COPY.md) improved two damaged bag outlines in each run. Both runs now miss 20 of the 82 damaged bags.

[Learning partial colour changes](MATERIAL_PROFILE.md) improved bottle structural Dice from 67.29% and 60.48% to 76.74% and 77.36%. Removing one large false alarm on a good bottle contributed substantially to the second run.

[Separating duplicate objects from unfamiliar material](SLOT_PAIR.md) raised pushpin structural Dice to 80.08% and 79.20%. Both runs missed four of 81 damaged trays.

[Following visible tips on unfamiliar objects](SLOT_REPAIR.md) improved the same six outlines in both runs without changing any other predictions.

[Measuring the widths of both ends](SLOT_PROFILE.md) recovered three damaged pins per run. A simpler comparison with the average normal width matched the neural predictor.

[Reconstructing broken components within learned slots](SLOT_BOUNDARY.md) improved six damaged tray outlines. Trying both directions with the average offset accounted for most of the gain.

[Restricting stain outlines to unfamiliar colours](SLOT_TINT.md) improved four and nine damaged tray outlines. Both runs still miss one bent tip.

[Following displaced tips within the learned length](SLOT_TRACE.md) lifted pushpins above 85% structural Dice in both runs.

[Learning from artificial obstructions](BAND_INTRUSION.md) recovered eight and six missed physical defects on bottles. Every logical bottle defect now has some overlap in both runs.

[Learning the visible material outline and patch edges](BAND_OUTLINE.md) improved four large defects per run and brought bottles above 85% structural Dice.

[Learning the outlines of enlarged parts](MOTIF_ZOOM.md) improved seven screw-bag warnings in each run. Pooled structural Dice across all five products now exceeds 85% in both runs. At this stage both runs still missed 20 of 82 damaged bags.

[Checking unfamiliar fragments against the expected inventory](MOBILE_FRAGMENT.md) recovered three and two missed physical defects in bags. The same check tightened a large warning in the second run.

[Comparing brightness across aligned parts](MOBILE_GLARE.md) recovered three further missed physical defects per run without changing earlier warnings. At this stage the detector missed 14 and 15 of 82 damaged bags.

[Projecting missing ends from aligned components](MOBILE_TIP.md) recovered four damaged bags in both runs. A central brightness comparison matched the neural ranking on these changes.

[Estimating intact edges around tears](OUTLINE_REPAIR.md) improved 11 outlines in both runs. The number of completely missed defects stayed the same.

[Refining unfamiliar object outlines](MOBILE_POLISH.md) raised screw-bag structural Dice from 84.03% and 83.01% to 84.96% and 83.95%. It changed seven and six outlines respectively, with no change in complete misses.

[Checking openings and smaller copies](MOTIF_CORE.md) recovered three damaged bags in both runs. Screw-bag structural Dice reached 85.51% and 84.72%.

[Learning when dim material is still present](MOBILE_WEAR.md) improved two damaged bags per run.

[Learning surface blemishes](BLEMISH.md) recovered four and three damaged boxes and one logical defect per run without adding false alarms. The newer detector now meets **15 of 15 pooled targets in both runs**. The tables include [nearby feature matching](FAMILIAR.md) and subsequent inventory checks. Run A uses baseline 42 with surface networks 42 and 7. Run B uses baseline 7 with surface networks 13 and 31. Each cell shows A followed by B.

| Product | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|
| Juice bottle | 90.07% / 90.07% | 85.68% / 85.96% | 89.49% / 89.54% |
| Breakfast box | 89.53% / 89.76% | 87.39% / 88.27% | 89.40% / 89.42% |
| Screw bag | 93.81% / 93.72% | 85.95% / 85.27% | 93.65% / 93.55% |
| Pushpins | 91.37% / 91.37% | 85.17% / 85.61% | 91.28% / 91.29% |
| Splicing connectors | 94.09% / 94.08% | 89.17% / 88.15% | 93.83% / 93.76% |
| All five | 92.14% / 92.16% | 87.11% / 87.56% | 91.74% / 91.71% |

[Recounting familiar parts](RECOUNT.md) recovered three and two missed type substitutions on bags. [Checking for missing material](SHORTFALL.md) recovered one more complete miss and corrected one badly misplaced warning in both runs. These changes left physical damage and good-photo predictions unchanged.

[Separating neighbouring parts](NEIGHBOUR.md) recovered the remaining five and eight completely missed logical bags. Both runs now overlap the marked defect on all 137 logical bags. Mean logical Dice on bags rose from 81.26% and 80.0021% to 84.70% and 84.68%.

The newer detector still uses hand-designed checks. In each run its predictions overlapped the marked defect on all 561 logical photos and flagged two of 575 good photos. The runs completely missed 45 and 47 of 432 physical defects, with 43 misses in common. The earlier hybrid system missed 52 damaged photos and flagged 12 good photos.

[A shared neural network for relationships between patches](LINK_GRAPH.md) predicted normal appearance more accurately than fixed averaging on all five products, even when each product was excluded from training the shared weights. Its localization scores remained low, so this experiment is separate from the detector scores above.

[Matching patches across positions](BAG_FLOW.md) improved image-level logical detection across all five products when each patch needed a distinct match. Pairing that alarm with neural outlines flagged 54 healthy pushpin trays. The experiment remains separate from the main inspector.

[Testing color shifts in inventory matching](BAG_SHIFT.md) reduced experimental false alarms from 58 to 25 by centering each photo. Mean logical Dice rose slightly in both runs but remained below 14%. The main inspector is unchanged.

[Predicting groups of related patches](BLOCK_PREDICT.md) placed the strongest warning inside 290 of 561 logical defects in both runs. Combining spatial and inventory scores improved this experimental network’s mean logical Dice from 14.63% / 14.78% to 17.42% / 17.77% across products. Fixed squares reached 19.19%. The proposals covered less than half the annotated area on a typical bottle and connector. The main inspector remains unchanged.

[Learning how far a replacement extends](BLOCK_EXTENT.md) raised the experimental network’s pooled logical Dice from 24.54% / 24.02% to 35.42% / 36.44% with a separate alarm trained on partial changes. A live fit reproduced the counts on all 1,568 photos per run. It still missed 132 / 131 logical bags and flagged 19 healthy pushpin trays in each run, so the main inspector is unchanged.

[Learning whether recurring centers are stable places or moving parts](SITE_ROUTE.md) gave the experimental selector 91.97% logical Dice on pushpins and 83.52% / 83.50% on bags. Complete logical misses across all five products fell from 338 / 341 to 144 / 146. Physical misses rose from 336 / 334 to 359 / 357. The model still relies on hand-designed decisions and the main inspector remains unchanged.

[Checking whether parts match their surroundings](SITE_MATCH.md) recovered 11 / 12 logical misses in the experimental selector and added three good-photo alarms in each run.

[Measuring the best possible score with fixed outlines](SITE_SCALE.md) showed that even perfect selection would leave all three spatial products below both targets. Adjusting for normal local variation recovered 17 / 20 logical misses with one extra good-photo alarm per run.

[Learning when the whole scene has changed](SITE_SCENE.md) raised shared selector logical Dice to 69.36% / 70.36% by correcting seven and nine full-frame connector outlines. Complete misses stayed unchanged.

[Moving the foreground independently of its background](SITE_RELOCATE.md) helped the shared ensemble correct 13 of 14 full-frame cases without expanding local warnings. Connector logical Dice reached 74.16% / 74.08%. The classifier trained on the other four products corrected 10 of 14.

[Testing a finer grid on local defects](SITE_FINE.md) recovered 16 / 18 logical and 23 / 25 physical misses with two / three extra false alarms. Most recoveries came from juice bottles. Only two additional small physical defects had overlap in each run.

[Learning small surface changes from good photos](SITE_MICRO.md) recovered 48 / 52 physical misses with one / two extra good-photo alarms. Combining the neural and global color checks helped most on pushpins. Global color distance alone drew more accurate small-defect outlines on average.

[Testing whether patches agree on the product variant](SITE_VARIANT.md) found that photo-level group labels gave weak supervision for local mismatches. Neither classifier consistently improved logical Dice. The previous detector stays in place.

[Measuring which windows predict the normal group](SITE_RELIABLE.md) showed that accurate local predictions on good photos can still fail to identify incompatible components.

[Comparing color and texture predictions](SITE_HIDE.md) recovered 11 logical bottle misses without changing physical or good-photo predictions. Removing the dominant region from the texture classifier failed validation.

[Learning material regions by predicting patch locations](SITE_MIX.md) recovered ten logical and nine physical breakfast-box misses in both runs. Restricting the check to the spatial route avoided oversized warnings on pushpins.

[Learning which local appearances recur](SITE_PRESENCE.md) recovered six more of the eleven changed mixtures. With a separate check on overlapping regions, logical misses across all products fell to 95 / 94 without additional alarms on good photos.

[Predicting the same path from both ends](SITE_PAIR.md) reduced complete logical misses on connectors to 22 in each run, with one additional false alarm. Pooled structural Dice declined.

[Checking for breaks in a learned foreground](SITE_GAP.md) reduced connector logical misses from 22 / 22 to 12 / 11 and physical misses from 52 / 52 to 42 / 40. A direct color check had more false alarms.

[Learning where to recognize a product variant](SITE_FOCUS.md) raised bottle logical Dice to 70.06% / 70.21% without new false alarms. Complete logical misses fell from 26 to 18 in each run.

[Learning which regions have lost their usual contents](SITE_DENSITY.md) raised breakfast-box logical Dice to 74.52% / 73.97% and structural Dice to 67.23% / 66.40%. Most physical defects still have no overlap.

[Learning a balanced mixture from normal photographs](SITE_BALANCE.md) reduced logical misses on breakfast boxes to eight. Five-product pooled logical Dice reached 80.37% / 80.19%. Pooled structural Dice declined.

[Learning where detail belongs relative to its surroundings](SITE_ANCHOR.md) halved complete logical misses on bottles from 18 to nine. All 15 shifted or missing icons had some overlap.

[Learning where variant-dependent material ends](SITE_FILL.md) recovered all nine remaining logical bottle misses. Pooled combined Dice reached 80.24% / 80.16% across all five collections.
[Learning which patches normally vary together](SITE_ASSORT.md) raised breakfast-box logical Dice to 81.92% / 81.86%. All five products now clear the experimental pooled logical target in both runs.
[Distinguishing missing connections from unfamiliar colors](SITE_SPAN.md) raised combined connector Dice to 84.49% / 84.22% with unchanged miss counts.
[Learning inventories inside a discovered region](SITE_ORBIT.md) raised combined breakfast-box Dice to 81.13% / 80.82%. All five now pass both pooled logical and combined targets in this experiment.
[Checking disagreements in predicted size](SITE_RESIDUE.md) raised pooled structural Dice to 58.38% / 58.55% and reduced complete physical misses to 248 / 238.
[Recognizing oversized parts](SITE_SHELL.md) raised screw-bag structural Dice to 41.99% / 40.29%. Only five and six photos changed, so the improvement is concentrated in large defects.
[Estimating missing and extra material from aligned objects](SITE_PIECE.md) recovered nine complete pushpin misses per run. Mean structural Dice per damaged tray reached 32.94% / 34.14%.
[Localizing color changes around repeated objects](SITE_TINT.md) raised structural Dice to 46.70% / 43.96% on trays and 54.52% / 53.22% on bags. Complete physical misses across the five products fell to 217 / 215.

[Learning from bent and shortened points](SITE_BEND.md) raised experimental pushpin structural Dice to 57.81% / 53.38%. Across all five products both runs missed 198 of 432 physical defects.

[Learning local color and texture relationships](SITE_NOVEL.md) reduced experimental physical misses to 191 / 187 at the cost of 2 / 3 extra false alarms. Replacing existing compartment warnings proved harmful.

[Checking whether materials moved in both directions](SITE_EXCHANGE.md) corrected four large mixed-region outlines. Breakfast-box structural Dice reached 71.66% / 71.52% with no change in complete misses.

[Comparing patches within learned regions](SITE_OUTLIER.md) recovered 13 missed physical defects in breakfast boxes per run. Structural Dice reached 80.73% / 78.58% on boxes and 69.78% / 68.97% across all five products.

[Checking discoloration across the material profile](SITE_GRADIENT.md) improved bottle structural Dice to 66.06% / 67.74% without changing logical Dice or complete misses.

[Learning color loss on aligned end pieces](SITE_SUPPORT.md) recovered 15 / 14 connector misses. Connector structural Dice reached 66.13% / 64.76%, with logical and normal predictions unchanged.

[Checking broad warnings against learned composition](SITE_CONFIRM.md) cleared three false alarms per run and improved breakfast-box logical Dice to 86.96% / 86.28%. No additional damaged boxes were detected.

[Choosing the size of a warning](SITE_SHADE.md) raised breakfast-box structural Dice to 86.19% / 85.92%. Both runs now meet 11 of 15 experimental targets. The change improved two damaged outlines and left complete misses unchanged.

[Learning local color changes](SITE_DELTA.md) recovered 13 / 15 physical defects and 2 / 1 logical defects across three products, with two more false alarms per run.

[Learning which patch measurements belong together](SITE_RIPPLE.md) raised screw-bag structural Dice to 58.73% / 56.87% and recovered four / three physical misses without new false alarms.

[Checking connector relationships against visible bodies](SITE_SOCKET.md) raised mean logical Dice per connector to 80.07% / 80.66%. Both runs recovered six logical misses and cleared three false alarms.

[Learning the extent and number of solid parts](SITE_JOINT.md) raised connector structural Dice to 82.72% / 81.61% and recovered one physical miss per run. Most of the gain came from identifying which body was affected.

[Comparing each end with an aligned healthy example](SITE_TEMPLATE.md) raised connector structural Dice to 86.23% / 85.43%. Both runs now pass 12 of 15 experimental targets, with structural localization on juice bottles, screw bags and pushpins still below target.

[Checking pin ends after verifying tray contents](SITE_TIP.md) reduced complete physical misses from 12 to 4 and from 15 to 6 across the two runs. Pushpin structural Dice reached 67.08% and 64.16%.

[Learning foreign surfaces from artificial examples](SITE_SURFACE.md) raised pushpin structural Dice to 79.20% and 77.33%. The detector skips narrow corrections when a model gives broad warnings on healthy validation images.

[Aligning simulated cuts with the surviving piece](SITE_FRACTURE.md) raised pushpin structural Dice to 82.47% and 80.93%.

[Combining local detail with context for bent points](SITE_ARC.md) raised pushpin structural Dice to 83.34% and 81.54%, with one complete physical miss per run.

[Checking whether raw and smoothed color warnings overlap](SITE_STAIN.md) tightened stain outlines. Pushpin structural Dice reached 83.52% and 83.77%.

[Following faint boundaries on extra objects](SITE_BORDER.md) raised pushpin structural Dice to 85.11% and 85.35%. Both experimental runs now pass 13 of 15 pooled targets. The result is sensitive to one photo. Juice bottles and screw bags remain below the structural target.

[Looking for unexplained edges after recognizing the expected parts](SITE_UNEXPLAINED.md) raised screw-bag structural Dice to 67.07% and 65.84%. Both runs missed 31 of 82 physical defects completely.

[Separating bright patches from unexpected material](SITE_METAL.md) raised screw-bag structural Dice to 69.87% and 68.94% and reduced both logical and structural misses.

[Revisiting small warnings near a missing end](SITE_ENDPOINT.md) raised screw-bag structural Dice to 72.55% and 71.24%.

[Recovering gaps in a learned outer silhouette](SITE_WRAP.md) raised screw-bag structural Dice to 75.69% and 74.51%, recovering seven complete misses per run.

[Checking aligned print while protecting displacement warnings](SITE_PRINT.md) raised bottle structural Dice to 70.50% and 69.65%. Complete structural misses fell from 28 to 9 and 14.

[Checking whether the whole label turned](SITE_TURN.md) raised bottle structural Dice to 74.82% and 73.38% with no changes to logical or healthy predictions.

[Separating local surface changes from widespread color shifts](SITE_LIQUID.md) raised bottle structural Dice to 85.91% and 85.82%. Both runs now clear 14 of 15 pooled thresholds. Screw-bag structural localization remains below target.

[Learning outlines for enlarged parts and finding unexplained texture](SITE_FRAGMENT.md) raised screw-bag structural Dice to 79.12% and 76.66%, recovering two missed defects in each run.

[Checking broken rims, surplus parts and blocked openings](SITE_RIM.md) reduced structural misses to 6 and 7 of 82 screw bags. Structural Dice reached 80.65% and 78.68%.

[Rechecking paired lengths across rotations](SITE_LENGTH.md) reduced healthy bag alarms from 9 and 12 to 7 and 6. Mean logical Dice rose to 74.05% and 75.89%.

[Refining unfamiliar object outlines](SITE_POLISH.md) increased structural Dice on bags to 81.66% and 80.91%.

[Learning the extent of artificial stains](SITE_PIGMENT.md) increased bag structural Dice to 82.29% and 81.54%. Both runs missed six physical defects.

[Checking repeated lengths across brightness levels](SITE_CONTOUR.md) reduced false alarms on healthy bags to one and zero. Structural Dice reached 83.49% and 83.72%.

[Reconstructing torn edges](SITE_SEAM.md) and [checking dim surfaces](SITE_WEAR.md) brought bag structural Dice to 85.64% and 85.37%.

[Learning foreground texture from healthy inventory masks](SITE_DEBRIS.md) recovered two logical misses in each run and four and two structural misses on screw bags. Standalone screw-bag structural Dice reached 69.56% and 67.22%. The five-product replay reached 80.90% and 80.34% structural Dice, with 12 of 15 targets met.

[Separating color changes from whole components](SITE_CHROMA.md) improved standalone screw-bag structural Dice to 74.74% and 73.37%. The five-product replay reached 81.22% and 80.74% structural Dice, with 12 of 15 targets met.

[Learning which end is missing](SITE_ROD.md) removed one false warning on a screw while keeping all correct pixels. Standalone screw-bag structural Dice reached 75.07% and 73.68%. Forcing a decision introduced two complete misses, so uncertain cases retain both warnings.

[Rechecking link continuity](SITE_CONTINUITY.md) reduced healthy connector alarms from nine to one in both runs. Connector structural Dice reached 77.49% and 75.13%. The detector still completely missed 42 and 41 of 85 damaged connectors. Across five products, the standalone replay reached 82.28% and 81.69% structural Dice and passed 12 of 15 targets.

[Learning local wire damage and measuring gaps](SITE_WIRE_REVIEW.md) reduced connector logical misses to four in both runs and structural misses to 24 and 21. Mean logical Dice across all five products reached 80.33% and 80.30%. Structural Dice on connectors reached 79.04% and 78.49%. A fresh five-product run reproduced the earlier [strip checkpoint](SITE_STRIP.md) counts. The newer figures use replay.

[Checking connector housings](SITE_HOUSING.md) raised standalone connector structural Dice to 86.33% and 85.67%. Both replays now pass 13 of 15 pooled targets. The second run drops to 84.77% without one large defect. Juice bottles and screw bags still fall short on structural Dice. The separate hybrid results follow.

[Measuring how much a replacement repairs the inventory](BAG_REPAIR.md) improved mean logical Dice in all five categories at both seeds. The experimental matcher reached 14.57% and 17.44%, with the same 25 false alarms. The main inspector remains unchanged.

[Learning the usual mix of round parts](PEAK_SET.md) found a consistent two-and-two split on all 60 good validation bags. The experimental check still missed 88 of 137 logical bag defects and failed validation on pushpin trays.

[Learning two recurring lengths](EXTENT_SETS.md) recovered 41 and 31 of those 88 missed logical bags after calibration. It added eight and one false alarms respectively. This experiment remains separate from the main detector.

[Checking both ends of a part](EXTENT_PROFILE.md) reduced experimental false alarms on healthy bags from nine and three to two in both runs. Complete logical misses changed from 47 and 57 to 49 and 55. The main detector is unchanged.

[Learning where to find additional parts](EXTENT_DENSE.md) cut complete logical bag misses from 49 and 55 to nine and seven. Healthy alarms rose from two per run to ten and twelve. The separate reliability network removed three and one alarms at a cost of one additional miss per run.

[Checking whether a missing part still has visible material](EXTENT_MASS.md) raised the experimental bag detector to 81.61% and 80.82% pooled logical Dice. Mean logical Dice was 64.50% and 64.64%. This detector still lacks a dedicated physical inspection stage.

[Rechecking damaged components](PARTIAL_PARTS.md) raised the experimental bag detector to 83.53% and 83.50% pooled logical Dice and 81.79% and 82.45% combined Dice. It still missed 70 and 69 physical defects out of 82.

[A shared network trained on synthetic marks](FLANK.md) recovered the same damaged breakfast box with two separately trained model pairs. The second pair also flagged two healthy bottles. The current check compares the proposed marks with nearby features on good products. It recovered four and five physical defects over the previous baseline and added one false alarm in run B.

## How well does the newer detector outline a typical defect?

The [five-product audit](normal_parts/five_product_audit.py) checks all 15 targets using unrounded pixel counts. The table below gives each defective photo equal weight. Combined means include both kinds of defective photos. False alarms on good photos are reported separately and included in the pooled scores above.

| Product | Mean logical Dice | Mean structural Dice | Mean combined Dice |
|---|---:|---:|---:|
| Juice bottle | 87.83% / 87.81% | 72.34% / 72.73% | 81.66% / 81.80% |
| Breakfast box | 85.83% / 85.64% | 52.58% / 49.53% | 68.53% / 66.85% |
| Screw bag | 84.70% / 84.68% | 74.31% / 74.27% | 80.81% / 80.78% |
| Pushpins | 89.12% / 89.12% | 80.50% / 80.83% | 85.06% / 85.22% |
| Splicing connectors | 83.59% / 83.58% | 71.18% / 69.35% | 78.12% / 77.32% |
| All five | 86.16% / 86.12% | 69.90% / 69.04% | 79.09% / 78.69% |

Every product now exceeds 80% mean logical Dice in both runs. Splicing connectors now have the lowest mean logical Dice at 83.59% and 83.58%.

[Simulating light and shadow on damaged surfaces](RUPTURE.md) recovered the same previously missed fruit defect in both runs without changing any other predictions. [Checking stable surfaces across all five products](MOULD.md) recovered two more damaged boxes per run. A simpler contrast check matched the shared network with the same margin. [Learning the two outlines](FISSURE.md) improved both in both runs. [Aligning tilted components and learning their surfaces](INLAY.md) recovered ten and eight previously missed damaged connectors. [Learning which contact is occupied](COUPLING.md) recovered five and three more damaged connectors without adding any false alarms. [Comparing dark lines with changes in color and brightness](HAIRLINE.md) recovered two tray cracks in both runs. The shared neural classifier added no gain at the selected threshold. [Learning which details fit their surroundings](RIND.md) recovered two more damaged boxes in each run. [Choosing an inspection region from normal appearance](HABITAT.md) replaced that compartment-specific step, retained both detections and recovered one more damaged box and a bottle stain in each run. The [surface coverage audit](COHORT_COVERAGE.md) found that the first group excluded almost half the remaining physical misses. [Inspecting a second group and following unusual colors](COHORT.md) improved two box outlines. The shared network improved on simulated exchanges but failed to recover additional real defects.

[Reconnecting fragmented outlines](CONTOUR_TRANSFER.md) improved both selected breakfast-box objects in both runs. The shared neural classifier replaced the color threshold for these corrections. It did not recover any complete misses, and excluding boxes from its training reduced accuracy on both objects.

[Comparing separate bands of a surface](ANNULUS.md) recovered part of one more missed breakfast-box defect in each run. No other predictions changed. The margin was chosen after reviewing benchmark results.

[Testing a learned surface alarm](SIEVE.md) showed that even the best of five candidate outlines could not touch 32 and 34 remaining misses in the two runs. Product-specific calibration improved simulated detections but added false alarms on real good products. The detector remains unchanged.

[Scanning the full image with learned spatial expectations](CANOPY.md) produced candidate masks touching six previously missed physical defects outside breakfast boxes in each run. Sharing five slots between the two searches increased coverage from 17 and 16 misses to 21 and 19. The alarm rules did not reliably select these candidates, so the main scores are unchanged.

[Comparing proposed defects with good patches](EXEMPLAR.md) recovered a different missed connector in each run with no new false alarms. The rule uses agreement between scans and distances in their learned feature spaces. Its margin was selected with benchmark feedback.

[Calibrating the alarm on held-out good photos](QUORUM.md) preserved run A and partially recovered one more connector in B. The exploratory correction followed benchmark review. Two additional initializations performed worse, so the gain remains seed-sensitive.

[Learning to outline areas that lost texture](QUIET_PATCH.md) improved a covered food region but introduced a logical and a physical miss in each run. Both initial replacement rules reduced overall Dice.

[Comparing covered patches with simulated removals](OCCLUSION_PAIR.md) reduced excess pixels on one breakfast box. The tables now include this exploratory change. The two runs share a decision about when to replace an outline, so they are no longer independent at this step. Each retains its own proposed outline. Both lost some correct pixels and neither recovered any complete misses.

[A shared check for unusual combinations of color and texture](RARE_PATCH.md) partially recovered two missed connectors in A and one in B without adding false alarms. The same check was applied to empty predictions across all five products. Its conservative margin was selected after benchmark review. The tables include this change.

[Checking for unusually smooth surfaces](FINISH_TEXTURE.md) recovered one more breakfast box in A without adding false alarms. B already found this object. The tables include this change.

[Sharing a texture network across products](FINISH_CONTEXT.md) improved mean simulated texture-loss AUROC from 82.94% to 91.01% when each product was excluded from neural training. Modeling normal variation improved standalone structural Dice in both runs. It recovered no additional missed defects and added a false alarm in A, so the main results are unchanged.

No product reaches 85% mean structural Dice. Breakfast boxes show the largest gap between pooled and per-photo performance. These experiments used test feedback, so the results measure progress on this benchmark and still require blind evaluation.

## What does the newer inspector miss?

Imagine a bag with the right number of parts but one extra nut in place of a washer. The inspector must learn the usual mix and point to the mistake. If it highlights a large missing inventory correctly but overlooks many smaller swaps, its pooled score can still look good. Counting photos where it touched none of the marked area gives a second view.

These counts come from replaying the saved predictions through the latest inventory checks. Each pair shows runs A and B on the same photographs. Even a single overlapping pixel removes a photo from the miss count, so a low count alone cannot show that the outline was accurate.

| Product | What the inspector checks | Logical misses | Physical misses |
|---|---|---:|---:|
| Juice bottle | Does the label match the liquid, and is the fill level typical? | 0 / 0 of 142 | 5 / 4 of 94 |
| Breakfast box | Is each food in its usual compartment? | 0 / 0 of 83 | 27 / 29 of 90 |
| Screw bag | Are the counts and the pairing of lengths correct? | 0 / 0 of 137 | 7 / 7 of 82 |
| Pushpins | Are the pins and tray dividers in place? | 0 / 0 of 91 | 1 / 1 of 81 |
| Splicing connectors | Are the expected terminals connected by an intact wire? | 0 / 0 of 108 | 5 / 6 of 85 |

[Learning the mixture within a compartment](BLEND.md) recovered three breakfast boxes in each run. [Recovering faint attachments and learning wire shifts](RELINK.md) recovered the last three missed connectors in both runs. [Checking tray dividers](TRELLIS.md) eliminated the last three and seven logical misses on pushpins. Breakfast boxes and connectors together account for roughly three quarters of physical misses. These are the largest opportunities to improve how often the inspector finds the defect on an individual product.

## Learning where moving labels belong

[Tracking normal movement](MODE_TRACKS.md) raised standalone bottle logical Dice to 72.20% and 71.70%. Five-product logical Dice reached 76.97% and 78.05%. Both runs covered some of the marked area in all 36 missing-label photos without adding good-photo alarms. An extra neural confirmation step did not improve the selected template rule. The hybrid results above are unchanged.

## Checking which ingredients remain present

[Learning recurring color patterns](INGREDIENT.md) reduced standalone logical misses on breakfast boxes from 17 to 9 and 8. Both runs recovered eight of eleven previously missed substitutions without adding alarms on good photos. Five-product logical Dice reached 73.65% and 75.50%. The hybrid results above are unchanged.

## Learning where materials change

[Comparing normal patches at corresponding locations](REPEATABLE.md) separated the dry-food region of breakfast boxes into two areas. Standalone logical Dice reached 73.06% and 74.66% across five products. Logical misses on boxes fell from 51 to 17 at both starts. Each run added one good-photo alarm. The hybrid results above are unchanged.

## Learning which appearances go together

[Comparing two independently observed regions](MODE_ISLANDS.md) raised standalone logical Dice across five products to 68.74% and 69.70%. The new stage discovered a fruit-icon patch and used surrounding color to predict the same group. It reduced complete logical misses on bottles from 95 to 52 and from 84 to 46. Its broad outline remains a poor fit for small defects. The hybrid results above are unchanged.

## Learning where a shortened part should end

[Estimating available space and expected lengths](MOTIF_SPACE.md) raised standalone screw-bag logical Dice to 85.78% and 85.90%. Across five products, standalone logical Dice reached 65.62% and 66.67%. Complete logical misses on bags rose by one in the first run and stayed unchanged in the second. The hybrid scores above are unchanged.

## Learning where repeated items belong

[Discovering 15 pushpin positions](CONSTELLATION.md) eliminated all pushpin false alarms and raised standalone logical Dice across five products to 57.84% and 60.57%. Pushpin logical Dice reached 89.96% and 90.00%. A simple area control matched or slightly exceeded the neural classifier. Physical damage remains difficult, with 73 and 68 complete pushpin misses out of 81. The hybrid results above are unchanged.

## Learning how far a product normally extends

[Learning foreground spread](LEARNED_SPREAD.md) raised standalone logical Dice from 46.01% to 52.32% and from 47.00% to 54.65%. The change affected 14 connector scenes with whole-frame annotations. Only three and four complete misses were recovered. Mean logical Dice per photo reached 23.00% and 23.26%. The hybrid scores above are unchanged.

## Telling a broken part from a missing one

[Checking whether a part is still present](MOTIF_PRESENCE.md) narrowed seven oversized warnings on damaged screw bags and kept all twelve logical shortage warnings. In the standalone experiment, structural Dice on bags rose from 1.93% to 6.98% and from 2.06% to 5.67%. Both runs still missed 69 of 82 damaged bags entirely. The hybrid results above are unchanged.

## Learning the mix of moving components

[Counting recurring objects by appearance](OBJECT_QUANTITY.md) raised standalone screw-bag logical Dice from 22.95% to 61.38% and from 25.08% to 67.97%. Both runs discovered four moving objects and learned to expect two of each of two types. Five-product logical Dice reached 46.01% and 47.00%. All gains came from bags. Seven physically damaged bags triggered broad shortage warnings and structural Dice fell. This standalone experiment remains separate from the hybrid results above.

## Learning which fine details should persist

[A shared check for disappearing detail](FIXED_DETAIL.md) recovered four recurring missing-divider cases. Across five products, the standalone experiment reduced logical misses from 327 to 316 and from 331 to 325. Good-image alarms remained at 37 and 44. Pushpin mean logical Dice rose from 19.94% to 27.13% and from 19.60% to 24.59%. Earlier quantity predictions were replayed. The hybrid results above are unchanged.

## Testing shortages and surpluses

[Using the direction of a quantity change](SIGNED_QUANTITY.md) raised the standalone model’s pooled logical Dice from 25.68% to 34.00% and from 26.06% to 33.46%. The largest gain was on pushpins, where narrower outlines also missed several small defects entirely. Structural Dice fell. This experiment has not replaced the hybrid inspector.

## Learning which quantities stay constant

[A shared neural vocabulary](CONSERVED.md) measured how much of each pattern appeared in normal photos. A finer grid with early averaging raised standalone screw-bag logical Dice from 11.89% to 21.12% and from 14.08% to 22.42%. Both runs had zero good-bag alarms with one learned quantity. Across all five products the finer grid reduced pooled logical Dice at both starts. Broad masks still miss or poorly outline many individual parts. This remains a separate experiment.

## Testing one set of neural weights across five products

[A standalone shared model](MASKED_MOSAIC.md) learned from all 1,778 normal training photos. It used the same weights across products with collection-specific normal statistics. Summing scores over connected regions improved pooled logical Dice from 10.01% to 29.51% and from 6.38% to 27.00% across two starts. The local control still did better on logical Dice with this scoring method. The model struggled especially with moving components in screw bags. The main results above still use the hybrid system.

## Learning when to reconsider an existing warning

[Testing context without the material route](CONTEXT_GAIN.md) reproduced the correction on box 039 without checking a route or requiring a fixed doubling of the mask size. Both sets of four starts retained 52 physical misses, 12 good-photo alarms and all 15 pooled goals. This experiment matches the previous result on the original starts. The earlier pipeline still uses routes. Only one photo changed, and the decision was refined after a regression on a connector.

## Learning when a reflection belongs on a surface

[Learning from strong normal reflections](HIGHLIGHT_CONTEXT.md) replaced a brightness contrast rule. [Calibrating after the context decision](CONTEXT_CALIBRATION.md) retained the partial recoveries on boxes 006 and 022 with both sets of training starts. The fresh five-product replay reached 86.778% and 86.814% structural Dice with 54 and 53 complete physical misses respectively. Only the second set recovered box 015. Both kept 12 good-photo alarms, all 15 pooled targets and some overlap on all 561 logical cases. The earlier stages were replayed. A [separate attempt to learn reflection continuity](GLINT.md) added false alarms and was excluded.

## Finding narrow reflections

[Learning from simulated reflections](LUSTER.md) recovered parts of two large missed breakfast-box defects in both training pairs. The fresh replay reached 91.539% logical, 86.778% structural and 91.115% combined Dice with starts 42 and 7. Mean structural Dice reached 67.220%. Complete physical misses fell from 56 to 54 out of 432, with 29 remaining on breakfast boxes. All 561 logical cases retained overlap. Good-photo alarms stayed at 12 out of 575. The previous stages were replayed from saved counts.

## Finding a foreign object among small pieces

[A shared check for unexpected color and texture combinations](SCALE_COHERENCE.md) recovered breakfast box 004 in both training pairs. The fresh replay reached 91.539% logical, 86.614% structural and 91.101% combined Dice with starts 42 and 7. Mean structural Dice reached 66.964%. Complete physical misses fell from 57 to 56 out of 432. All 561 logical cases retained overlap and 12 of 575 good photos triggered alarms. Only one large defect changed in this retrospective comparison.

## Finding a second damaged area

[Comparing nearby spots](COMPANION.md) improved the outline on one breakfast box. The first puncture provided a visual example for finding the second. In the fresh five-product replay, mean structural Dice moved from 66.702% to 66.778%, with 57 complete physical misses remaining. This retrospective change only affected one photo.

## Finding small punctures

[Learning from simulated depressions](LOCAL_HOLLOW.md) recovered two breakfast-box defects across two sets of four training starts. The fresh five-product replay reached 91.539% logical, 86.385% structural and 91.080% combined Dice. The mean structural score per damaged photo rose from 66.45% to 66.70%. Complete physical misses fell from 59 to 57 out of 432, including 32 breakfast boxes. All 561 logical cases retained some overlap. Good-image alarms remained at 12 out of 575. The previous stages were replayed from saved counts.

## Learning to spot a small step in a wire

The last completely missed logical defect was connector 007. The wire ends nearly touch, but their centers are offset. We taught a small network to recognize a lasting sideways step along a path. It practiced on measurements from good images with simulated steps, short deviations and smooth bends. It learned to mark both edges of the affected area. The check runs only when the earlier detector is silent and a suitable path was learned. We reject measurements that jump by more than the largest simulated step (1.1 wire widths), because the tracker sometimes follows a different object.

With seed 42 the new mask covered 86 of 90 marked pixels and highlighted 108 pixels in total. The mean logical Dice across connector defects rose from 84.06% to 84.87%. All four starts (42, 7, 13, 31) recovered the defect. Seed 7 added a false alarm on good connector 068. The other three changed only 007.

Replaying the saved predictions with the fresh screw-bag group and seed 42 for this correction gave **561/561 logical images with some overlap**. Mean logical Dice was 84.79%. The pooled scores below barely changed because the affected area was tiny. Structural misses remained at 59/432 and good-image alarms at 12/575. The mean structural Dice per defective photo was 66.45%. Breakfast boxes accounted for 34 of those misses.

This is a retrospective correction prompted by a known failure. We refit the path model and reused the earlier predictions. The hand-designed simulation and tracking checks remain research assumptions. Reproduce the comparison from the repository root with the project Python environment.

```bash
python -m normal_parts.path_shift_results
mkdir -p /tmp/path-check
python -m normal_parts.path_shift_check .artifacts/five/splicing_connectors /tmp/path-check 42 7 13 31
```

The first command compares archived counts. The second regenerates the four separate records for comparison with the corresponding seed entries in normal_parts_path_shift.json.xz.


## Earlier comparison of attachment directions

[Learning which way each part extends](ATTACHMENT_EXTENT.md) recovered
all remaining logical misses in the two main screw-bag groups. The
first group went from three complete misses to zero, and the fresh
group from two to zero. A second pair of correction models reproduced
the recoveries. All 15 pooled goals still pass in both main comparisons.

| Product | Logical Dice | Mean logical Dice per defective photo | Complete logical misses | Structural Dice | Combined Dice |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 86.24% | 84.60% | 0/142 | 85.17% | 86.16% |
| Breakfast box | 86.70% | 82.30% | 0/83 | 87.06% | 86.83% |
| Screw bag, fresh group | 96.65% | 86.76% | 0/137 | 85.04% | 96.42% |
| Pushpins | 88.21% | 84.33% | 0/91 | 85.23% | 88.17% |
| Splicing connectors | 94.14% | 84.06% | 1/108 | 85.89% | 93.72% |

Across 1,568 photographs the fresh comparison reached 91.54% logical,
86.38% structural and 91.08% combined Dice. Predictions overlapped
the marked region on 560 of 561 logical cases. Connector 007 remains
a complete miss. Partial overlap can still mean poor localization.
Physical misses remained at 59 of 432 and false alarms at 12 of 575
good photos. The replay retains previous predictions for the other
four products. Of 924 overlapping bag combinations, 752 had zero
logical misses and only 455 passed the structural target with the
fresh correction start. This is a retrospective benchmark.

## Earlier comparison of narrow foreign objects

A [shared neural check for narrow foreign objects](FILAMENT.md) recovered
one previously missed breakfast-box defect. At training starts 42 and 7
it covered 703 of 773 marked pixels on that photo. Repeating the new step
on breakfast boxes with starts 13 and 31 recovered the same defect and
one additional case. The table uses 42 and 7 for the new step on all
five products and the fresh screw-bag group.

| Product | Logical Dice | Structural Dice | Combined Dice | Mean structural Dice per damaged photo | Complete physical misses |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 86.24% | 85.17% | 86.16% | 69.91% | 8/94 |
| Breakfast box | 86.70% | 87.06% | 86.83% | 46.48% | 34/90 |
| Screw bag | 96.62% | 85.04% | 96.40% | 77.31% | 4/82 |
| Pushpins | 88.21% | 85.23% | 88.17% | 79.68% | 0/81 |
| Splicing connectors | 94.14% | 85.89% | 93.72% | 60.68% | 13/85 |

Both main comparisons still pass **15 of 15 pooled targets**.
Across 1,568 photos, the fresh comparison reached 91.53% logical,
86.38% structural and 91.07% combined Dice. Complete physical misses
fell from 60 to 59 of 432, with 12 of 575 good photos flagged.
The new step was trained separately on each product using the same
procedure. The replay uses saved earlier predictions and benchmark-informed
rules. The earlier screw-bag stability limitation still applies.

## Earlier comparison of rim and opening corrections

[Learning to distinguish ridged rims and empty centers](OPEN_CORE.md)
improved screw-bag structural Dice from 85.684% to **86.155%** for
the first group and from 84.580% to **85.039%** for the fresh group.
Both correction training starts produced these scores. Both main
comparisons now pass **15 of 15 pooled targets**. Across 1,568 photos
the fresh comparison reached 91.53% logical, 86.36% structural and
91.07% combined Dice.

| Product | Logical Dice | Structural Dice | Combined Dice | Mean structural Dice per damaged photo | Complete physical misses |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 86.24% | 85.17% | 86.16% | 69.91% | 8/94 |
| Breakfast box | 86.70% | 87.03% | 86.83% | 45.46% | 35/90 |
| Screw bag, fresh group | 96.62% | 85.04% | 96.40% | 77.31% | 4/82 |
| Pushpins | 88.21% | 85.23% | 88.17% | 79.68% | 0/81 |
| Splicing connectors | 94.14% | 85.89% | 93.72% | 60.68% | 13/85 |

The fresh group uses different screw-bag fits and retains the other
four products' saved predictions. Only two images drove the gain.
Complete physical misses remain at 60 of 432. Depending on the correction
start, only 426 or 455 of 924 overlapping screw-bag groups cleared 85%.
The benchmark informed the design, and the system still uses engineered
rules. The results need independent validation.

## Earlier comparison of competing locations

[Reviewing competing locations](PLACEMENT.md) recovered a missed
screw-bag defect in the fresh group. Its structural Dice rose from
83.46% to **84.58%**, with mean structural Dice per damaged photo
rising from 75.93% to 76.765%.
Logical Dice remained 96.62% and combined Dice reached 96.38%.
Both main groups now miss 4 of 82 damaged bags completely.
The first group remains at 85.68% structural Dice.

The fresh five-product replay reached 91.53% logical, 86.33% structural
and 91.07% combined Dice. Both configurations missed 60 of 432 damaged
products. The first passed 15 targets and the fresh comparison passed
14. Only 218 or 228 of the 924 overlapping screw-bag groups cleared
the structural target, depending on the correction start. This is a
benchmark-informed replay using saved base predictions. Run
`python -m normal_parts.placement_results 1042` and repeat with 42.

## Earlier shape and opening check

A [shape and opening check](SHAPE_ALARM.md) recovered one previously
missed physical defect in each screw-bag group without adding a false
alarm. The first group reached 85.68% structural Dice with 4 of 82
complete misses. The fresh group reached **83.46%** with 5 of 82 misses.
Its logical and combined Dice were 96.62% and 96.36%.

Across all five products the fresh configuration reached 91.53% logical,
86.26% structural and 91.06% combined Dice. It missed 61 of 432 damaged
products completely. The first configuration missed 60. The fresh
comparison still passes 14 of 15 targets and the first passes 15.
Only 187 or 198 of 924 overlapping screw-bag groups cleared the structural
target. The additional models were retrained at starts 42 and 1042.
The replay keeps the previous predictions for the other four products.

## Earlier translation and reflection comparison

A [second reflection classifier and one-pixel shift check](GLOSS.md#check-the-warning-separately-from-its-surroundings)
reduced false alarms on good screw bags. The fresh group reached **96.62%
logical, 83.36% structural and 96.36% combined Dice**. Three of 122
good bags triggered warnings. All six complete physical misses remained.
The first group stayed at 96.73%, 85.65% and 96.51%, respectively.

Across 1,568 photos, the fresh comparison reached 91.53% logical,
86.25% structural and 91.06% combined Dice. The first configuration
passed 15 of 15 targets and the fresh comparison passed 14. Only 168
or 179 of 924 overlapping screw-bag groups cleared 85% structural Dice,
depending on the correction training start. Both starts preserved all
1,080 artificial insert warnings in the reflection stress test.
This replay uses saved predictions and benchmark-informed decisions.
Run `python -m normal_parts.shift_empty_results` to reproduce it.

## Earlier reflection comparison

The [reflection check](GLOSS.md) suppressed one false alarm on a good
screw bag. The first group was unchanged. For the fresh group, logical
Dice reached 96.61%, structural Dice **82.79%** and combined Dice 96.34%.
Across 1,568 photos, that configuration reached 91.53% logical, 86.21%
structural and 91.06% combined Dice, still passing 14 of 15 targets.
The number of completely missed physical defects remained 62 of 432.
The first configuration still passed 15 of 15.

The gain reproduced at both starts, but the model erased some artificial
inserts with soft edges. Training with softer examples fixed that control
at the cost of the real-image gain at one start. These are experimental
alternatives. The reflection check needs more validation before deployment.

```sh
python -c 'from normal_parts.split_progress import progress, read, Path; progress(Path("."), read(Path("normal_parts_gloss_1042.json.xz")), trimmed=True)'
```

## Earlier packaging correction

[Removing excess packaging from warnings](SPILL.md) improved screw-bag
structural Dice from 85.25% to **85.65%** for the first group and from
81.26% to **81.79%** for the fresh group. Logical Dice stayed at 96.73%
and 96.58%. Combined Dice reached 96.51% and 96.32%. The gain in each
main group came from one dark screw. Across overlapping groups, 90 of
924 passed the structural target, up from 36. Both correction training
starts agreed on the main scores.

The five-product replay passed 15 of 15 targets in the first configuration
and 14 in the fresh comparison. Pooled structural Dice over 1,568 photos
reached 86.40% and 86.14% respectively. Complete physical misses remained
61 and 62 of 432. The other four products reuse the earlier predictions.
These benchmark-informed results still need independent validation.

```sh
python -c 'from normal_parts.split_progress import progress, read, Path; progress(Path("."), read(Path("normal_parts_spill_42.json.xz")), trimmed=True)'
```

## Earlier outline completion comparison

[Completing partial outlines after voting](AGREEMENT.md#completing-an-existing-warning-after-voting)
raised fresh screw-bag structural Dice from 79.60% to **81.26%**.
Logical Dice was 96.58%, combined Dice was 96.30% and mean structural
Dice per damaged photo was 74.71%. Six physical defects were still missed.
The other four products and the first screw-bag group stayed unchanged.
The fresh comparison passed 14 of 15 targets across 1,568 photos, with
91.52% logical and 86.10% structural Dice pooled across products.
Only 36 of 924 overlapping screw-bag groups cleared the structural target.
This replay uses saved predictions from the earlier models.

```sh
python -c 'from normal_parts.split_progress import progress, read, Path; progress(Path("."), read(Path("normal_parts_consensus_band.json.xz")))'
```

## Earlier surface and texture comparison

A [surface model trained on simulated cuts](SURFACE_SPLIT.md) expanded
several partial warnings and recovered a completely missed cut. Both
breakfast-box retrainings improved mean structural Dice by more than two
percentage points with no extra false alarms. The new comparison also
includes the [separate texture vote](AGREEMENT.md#recovering-a-texture-warning-lost-in-the-final-vote)
for screw bags.

| Product | Logical Dice | Structural Dice | Combined Dice | Mean structural Dice per damaged photo | Complete physical misses |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 86.24% | 85.17% | 86.16% | 69.91% | 8/94 |
| Breakfast box | 86.70% | 87.03% | 86.83% | 45.46% | 35/90 |
| Screw bag, first group | 96.73% | 85.25% | 96.50% | 76.36% | 5/82 |
| Screw bag, fresh group | 96.58% | **79.60%** | 96.27% | 74.31% | 6/82 |
| Pushpins | 88.21% | 85.23% | 88.17% | 79.68% | 0/81 |
| Splicing connectors | 94.14% | 85.89% | 93.72% | 60.68% | 13/85 |

Run `python -m normal_parts.split_progress`. The table uses the verified
start-42 breakfast-box run, a replay of the two alternative screw-bag
groups and earlier verified predictions for the three unchanged products.
The first configuration passed all 15 pooled targets. Substituting the
fresh screw-bag group passed 14. It gave 91.52% logical, 86.00% structural
and 91.03% combined Dice across 1,568 photos, with 62 of 432 damaged
products completely missed. The screw-bag gain came from one photo. These
are known-benchmark results. The route and combination rules still involve
engineering and independent generalization remains untested.

## Earlier weighted vote and repeatability

The [weighted vote experiment](AGREEMENT.md) passed all 15 pooled targets once. When we repeated just the screw-bag training with six different starts, 14 of 15 passed. Screw-bag structural localization remains unreliable. Only 29 of 924 possible six-run groups passed that target. All 924 passed logical and combined localization on screw bags. The groups share training runs and test photographs.

| Product | Logical Dice | Structural Dice | Combined Dice | Mean structural Dice per damaged photo | Complete physical misses |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 86.24% | 85.17% | 86.16% | 69.91% | 8/94 |
| Breakfast box | 86.70% | 86.77% | 86.77% | 43.32% | 36/90 |
| Screw bag, first group | 96.73% | 85.25% | 96.50% | 76.36% | 5/82 |
| Screw bag, fresh group | 96.58% | **78.04%** | 96.23% | 73.54% | 7/82 |
| Pushpins | 88.21% | 85.23% | 88.17% | 79.68% | 0/81 |
| Splicing connectors | 94.14% | 85.89% | 93.72% | 60.68% | 13/85 |

The two screw-bag rows are alternatives on the same 341 images. We retrained the other four products at start 42 with the same route selector. All 1,227 records matched the earlier verified counts. The mobile route combines six fits. Other routes use one. The additional cost and the engineered decision to combine masks are limitations.

Across the 1,568 photographs, the first configuration achieved 91.56% logical, 86.22% structural and 91.08% combined Dice. Giving each damaged image equal weight reduced structural Dice to 65.61%. Substituting the fresh screw-bag group gave 91.52%, 85.73% and 91.01% pooled Dice respectively, with 65.07% mean structural Dice. A high score across products can hide a failure on one category. We still require each product to meet its own targets.

Run `python -m normal_parts.agreement_progress` and `python -m normal_parts.agreement_progress --offset 1000` for the two comparisons. See [training stability](AGREEMENT.md#all-six-fit-groups-from-the-twelve-starts) for the complete grouping study.

## The earlier full detector

The full detector combines neural networks with checks we designed by hand. [Checking for material outside the usual parts](REMNANT.md) improved screw-bag structural Dice from 6.98% and 5.27% to 26.32% and 16.53%. Each cell below shows the range over the two runs. Dice measures how closely the highlighted area overlaps the marked defect. A perfect match scores 100% and no overlap scores 0%.

| Product | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|
| Target | >80% | >85% | >80% |
| Juice bottle | 88.44–89.23% | 86.55–86.63% | 88.21–88.90% |
| Breakfast box | 88.46–88.56% | 87.49–87.67% | 88.30–88.44% |
| Screw bag | 96.83–96.98% | 85.28–85.48% | 96.60–96.75% |
| Pushpins | 93.49–93.51% | 85.44–85.63% | 93.37–93.39% |
| Splicing connectors | 94.35% in both | 87.02–87.17% | 93.96–93.97% |

All 15 targets passed twice. These are pooled scores. We combine pixel counts across photographs before scoring, so a large defect contributes more than a small one. Combined Dice pools logical and physical defects together. A 90% score does not mean 90 out of 100 products were inspected correctly.

In both runs the highlighted area touched the defect on all 561 logical cases. That can mean only partial overlap. Physical damage was harder. The detector completely missed 14 or 16 of 90 damaged breakfast boxes, 9 of 85 damaged connectors and 8 of 82 damaged screw bags. Giving each damaged breakfast box equal weight reduces its structural score to 57.39–58.75%.

The [full evaluation](CLOSED_EDGES.md) can be checked with `python -m normal_parts.closed_edges_results` using the `enclosing` results.

## What we want the system to learn by itself

| Product | Question the detector needs to answer |
|---|---|
| Juice bottle | Does the fruit picture match the liquid, and is the fill level normal? |
| Breakfast box | Is each kind of food in its usual compartment? |
| Screw bag | Are the right numbers of each kind of part present, even when they move around? |
| Pushpins | Does each slot contain the expected number of pins, and are the dividers intact? |
| Splicing connectors | Do the wires and their connections match the patterns seen in good examples? |

The [shared logical experiment](NEURAL_CUT.md) explores how to learn these checks from normal images. It evaluates different ways to use the patterns learned from each product. The selection rules still involve engineering. The experiment reuses saved predictions for unchanged stages. Its scores cover logical localization only.

Training used good photographs. We examined benchmark mistakes during development and used them to choose improvements. These five products therefore show progress on a known benchmark. A fair test of generalization still needs fresh data and a fixed method.

## Earlier shared approach with a single fit per product

The [previous five-product verification](PAIRED_NOVELTY.md#checking-the-five-product-comparison) matched the selected route and all three per-image pixel counts across 3,136 evaluations. We retrained the integrated inspector on bottles, pushpins and connectors, and used earlier verified fits for the unchanged breakfast-box and screw-bag paths.

The shared approach applies the same procedure to each collection of good photographs. It still uses human-designed rules to choose which patterns to learn. It clears 14 of 15 targets across both training runs. Every product passes logical and combined localization. Only screw bags fall short on physical damage in these two runs. An extra pushpin run at seed 13 dropped to 18.33% structural Dice and flagged 18 good trays. A [limit on warning size](THIN_PARTS.md#verification-of-the-growth-limit) raised that score to 80.52% with two false alarms. Both main runs stayed unchanged. The extra run still falls short.

The [six-start pushpin check](THIN_PARTS.md#do-the-improvements-survive-new-training-starts) exposed another failure. One individual run scored 74.61% logical, 15.64% structural and 72.11% combined Dice. A [component-size limit](THIN_PARTS.md#six-complete-reruns-with-the-component-size-limit) improved those to 75.39%, 47.80% and 74.84% respectively. Choosing the median warning size from three runs brought all 20 groups above the logical and combined targets. Only two groups passed structural localization.

The [normal-image color selection experiment](ROLE_PALETTE.md) brought all six individual pushpin runs above the logical and combined targets. At start 23 it raised logical Dice to 88.22% and structural Dice to 83.98%. Two other starts lost some structural accuracy. Only two of six individual starts passed the structural target. The two main runs reproduced their earlier results.

On [three fresh paired starts](ROLE_PALETTE.md#three-fresh-paired-starts), validation-based color selection improved all three pushpin metrics each time. Logical Dice reached 86.54–88.21% and combined Dice reached 86.51–88.14%. Structural Dice reached 82.49–84.34%. All three runs missed logical case 046.

The [linked-count correction](ROLE_PALETTE.md#five-complete-linked-count-runs) preserved a warning about an empty slot when a texture warning appeared elsewhere. It recovered all six complete logical misses across those three runs, bringing logical Dice to 87.56–88.51%. All five fits now overlap every logical defect. Physical damage and good-tray counts stayed unchanged, so the extra starts remain below the structural target. The two main runs retained all their earlier pixel counts.

| Product | Logical Dice | Structural Dice | Combined Dice | Damaged images with no overlap |
|---|---:|---:|---:|---:|
| Juice bottle | 86.24–87.09% | 85.17–85.28% | 86.16–86.91% | 8–11 of 94 |
| Breakfast box | 86.16–86.70% | 86.77–86.82% | 86.37–86.77% | 34–36 of 90 |
| Screw bag | 96.32–96.60% | 83.39–83.69% | 96.09–96.34% | 4–8 of 82 |
| Pushpins | 87.80–88.21% | 85.09–85.23% | 87.76–88.17% | 0 of 81 |
| Splicing connectors | 94.14–94.32% | 85.89–86.32% | 93.72–93.90% | 13 of 85 |

The [new material check](PATCH_DENSITY.md) learns which combinations of color and texture are unusual at each location. Looking for a connected region of strong evidence recovered two and four previously missed breakfast boxes. Mean Dice per damaged box rose to 43.32% and 45.01%. No new good boxes were flagged in the two complete runs. An extra training start of the new network produced an additional false alarm.

Run `python -m normal_parts.detail_progress` to reproduce the five-product table. The latest full screw-bag fits use [rotation confirmation](DIM_REPETITION.md) to check faint objects and [surface comparisons](COMPACT_FINISH.md) to narrow ambiguous warnings. Each fit recovered one missed defect and narrowed one other warning. Neither changed any logical counts or alarms on good bags. The other products retain earlier verified predictions, including the two complete breakfast-box runs. The [neural outline check](ALTERED_PARTS.md) then extended warnings on 20 and nine damaged bags, respectively. The [tear check](GAP_PRACTICE.md) trimmed excess pixels along the package edge. Most of its gain came from one photo. Protecting earlier expansions kept 118 correct pixels at the cost of three extra pixels on two photos at start 42. Neither outline correction recovered any additional complete misses. The [length review](AXIS_REVIEW.md) then recovered one missed cracked component per run and narrowed two other warnings. The [attachment review](ANCHOR_REVIEW.md) recovered a missing end on one additional bag in each run, even though the earlier detector reported the expected number of landmarks. The [regional patch check](PATCH_MASS.md) recovered another object in the first run by adding up evidence over a connected area when the final warning was empty. We verified this last step with refitted patch networks and saved attachment masks. The [symmetry check](TURN_SUPPORT.md) then extended six small warnings per run using matching edges outside the expected inventory. Both full screw-bag refits matched the predicted pixel counts on all 682 evaluations. The [repeated pattern check](MOTIF_GAP.md) then recovered two additional damaged bags in both runs with no new false alarms. We refit that check on the saved symmetry predictions. The [local surface network](STRIP_PRACTICE.md) recovered three further missed defects per run by practicing on aligned normal parts with simulated edge loss and disturbed texture. Both full screw-bag refits matched the expected counts across 682 evaluations. A separate network start at 13 added false alarms on both alignments. The [learned boundary correction](EDGE_BAND.md) raised structural Dice by 0.29 and 0.31 percentage points. Both integrated retraining runs reproduced all 682 expected pixel-count records. Complete misses stayed unchanged. We excluded a [dark opening correction](ENCLOSED_SPACE.md) that erased simulated defects. The remaining four products use their earlier verified predictions.

The [radial edge search](RADIAL_PROFILE.md) and [smooth line correction](VARIABLE_LINES.md) improved screw-bag structural Dice from 80.20% to 82.70% and from 82.31% to 83.12%. Most of this gain came from better outlines on two photographs. All four complete refits reproduced the expected counts for 341 images each. The two stages changed no logical counts, good-image alarms or complete misses. The [adjacent pattern check](PAIRED_DETAIL.md) then recovered part of one more outline in each run, bringing structural Dice to 83.39% and 83.69%. The 85% structural target remains open.

The [earlier screw-bag check](BOUNDED_GROWTH.md) extends a warning to nearby color boundaries and uses a network trained on good parts to trim excess pixels. It skips trimming when the inventory model raises a warning. Both complete runs improved structural Dice without changing the number of complete misses or false alarms. The seven-pixel expansion limit and three-pixel trimming limit remain manual choices.

An [earlier check for blocked openings](OPENING_SCAN.md) found two previously missed damaged bags in each full run. It raised structural Dice to 72.50% and 75.69% without adding false alarms. Two extra training starts of the new check missed both defects.

Two [earlier screw-bag runs](TIP_MEMORY.md#full-detector-with-both-corrections) improved structural Dice from 70.47% to 72.21% and from 73.61% to 75.42%. A [network trained on rough outlines](PROMPT_OUTLINE.md) helps extend warnings into nearby areas of unusual color. The inspector also learns where the ends of long parts normally appear. On three damaged bags it narrowed the warning to the correct end. These changes improved boundaries but recovered no complete misses.

The [connection network](CONNECTION_WITNESS.md) learned by comparing normal connections with rearranged ones. It helped remove two false alarms per run while preserving logical detections. Redrawing affected ends improved overlap, though both runs still missed 13 damaged connectors. Two full connector fits matched the expected counts across 624 evaluations. With earlier stages fixed at seed 7, only 13 of 20 extra network starts cleared 85%. Run `python -m normal_parts.connection_progress` for the previous comparison.

The latest bottle checks look for [unusual liquid color](TINT.md) and [turned labels](SPIN.md). If a picture is sideways, the detector can now highlight the entire turned label instead of just a few details. We also narrowed some overly broad warnings about surface damage. Both new bottle runs crossed 85% structural Dice, though removing a single photograph can bring the score below target.

The [fragment network](FRAGMENT_SEARCH.md) practices finding missing pieces by removing parts of normal components. It scans the whole image when the earlier checks find nothing. We also [refined the edges of enlarged components](PROPOSAL_DIFFUSION.md). Two full screw-bag refits matched the predicted pixel counts on all 682 evaluations. The earlier comparison is available through `python -m normal_parts.fragment_progress`.

The [latest material and color checks](REGION_REPAIR.md) fill gaps inside regions where most patches appear misplaced and learn how color changes with lighting on shiny parts. At that stage both main breakfast-box runs rounded to 86.75% structural Dice. A third run at seed 13 reached 85.44% after the correction. We used that run during development. Screw bags still fall well short of 85%. The detector now checks whether a [background warning and a gap in the outline](BACKGROUND_INTRUSION.md) agree on the location of a possible tear.

The [patch comparison](INTERIOR_MEMORY.md) recovered three and six previously missed damaged boxes with no additional false alarms in the two main runs. Before the latest gap correction, the third breakfast-box fit at seed 13 reached 84.51% structural Dice and missed 39 of 90 damaged boxes. This extra fit shows that the two main runs alone can overstate stability.

The [component interior check](CORE_SURFACE.md) asks a second count network to confirm uncertain inventory warnings. It narrowed a dent warning, removed a false alarm and helped the second run clear the structural target alongside a separate check for dark stains. The first run stayed unchanged.

The [earlier material check](OVERHANG.md) finds objects extending into normally uncolored space. Comparing the entire object with normal examples helped preserve logical warnings. The check improved two breakfast-box outlines in each run, leaving the number of complete misses unchanged.

The [new label check](IMPRINT.md) independently looks for the expected printed details near each learned landmark. It narrowed many false warnings about missing components. It also recovered 12 and 17 previously missed defects in the two runs. Rotating the reference slightly during alignment reduced false alarms compared with translation alone.

The [attachment experiment](JUNCTION.md) learned where a wire usually meets each end. It recovered four previously missed defects in both runs. Including the loose fragment check left 13 complete misses in each run, with no change in logical scores or alarms on good connectors. Structural Dice was below 85% at that stage.

The [earlier connector experiment](STRAND.md) follows the curve of a wire and learns what an intact stretch looks like. It recovered seven and nine previously missed cases in the two runs. A third initialization of just the local network also flagged two additional good photographs.

An [earlier connector check](ISLAND_SURPLUS.md) pairs expected components with observed objects and examines what remains. A network trained on automatically generated outlines helped recover smaller objects. Only five or six damaged images changed, including two previously missed defects per run. Fresh integrated fits reproduced the updated counts on all 624 connector evaluations. A [third segmenter seed](ISLAND_SURPLUS.md#sensitivity-to-neural-training) exposed a false replacement, prompting a stricter overlap check.

We also [tested whether the surroundings could explain local damage](CONTEXT_NEIGHBORS.md). Replacing existing alarms reduced logical Dice, so the table excludes that experiment.

The [aligned component check](PAIRED_NOVELTY.md#requiring-a-cluster-of-strong-scores) recovered six to thirteen missed bottles without additional false alarms. It requires a cluster of high scores and only fills empty predictions, preserving the existing relationship warnings.

A [verified breakfast-box experiment](MATERIAL_NEIGHBORS.md#integrated-verification) recovered two more damaged trays per run. Applying it across all products raised false alarms on good bags, so the table uses it only when the system selects the material model.

A [network trained to recognize expected parts](INVENTORY_TEXTURE.md) helped separate extra objects from normal bag contents. It recovered some overlap on seven to nine previously missed damaged bags without flagging additional good bags. The comparison reuses earlier predictions.

The figures combine the [five-product comparison](VARIANT_RESIDUAL.md) with a [bottle orientation check](ROLE_ROTATION.md) and a [breakfast-box correction](STABLE_DETAIL.md). The bottle orientation results use saved predictions from separately trained stages. The bottle detector learned three groups from color. Comparing a bottle with others in its own group made unusual areas easier to spot. When the detector highlighted nothing, checking whether a label had turned caught another three or four damaged bottles.

On one breakfast box the detector marked a whole compartment despite finding all the expected contents. Using local contrast narrowed the warning to 34 pixels inside the defect. That removed over 90,000 excess pixels, but the warning still missed most of the 363 damaged pixels.

On pushpins, the detector [learned a normal part template](RECOLORED_PARTS.md) and removed a matching pin from the warning when the other object looked unfamiliar. This tightened warnings on 12 or 13 damaged images without changing any logical cases. A second network [learned to find missing fragments](PARTIAL_ERASURE.md) by practicing on normal images with part of an object hidden. Requiring an unusually low amount of material in the same compartment helped it recover nine additional damaged images per run without raising any new false alarms on good trays. These results combine separately evaluated stages.

The latest pushpin experiment [learned to find bent and shortened tips](AXIAL_DETAIL.md). The system aligns both ends of each component and practices on altered photographs. That step reduced complete misses from 38 to 17 or 18. Replacing the earlier patch check with a [color comparison](COLOR_DISTANCE.md) reduced them further to 15 or 16. The same color comparison also found damage on other products.

When two warnings compete, the detector can now [favor a strongly discolored region](COLOR_MAJORITY.md). On connectors it also [compares each end with healthy examples](ISLAND_APPEARANCE.md). This caught all 12 flipped ends. A [second check](ISLAND_DETAIL.md) compares strips within each end to narrow the warning around individual levers. It also uses neural reconstruction to confirm additional warnings.

On screw bags the detector practices finding [enlarged parts](MAGNIFIED_PARTS.md) and learns the [usual package outline](MASKED_OUTLINE.md). This reduced complete misses from 51 to 38 in one run and from 47 to 35 in the other. The first run added one false alarm.

The shared approach missed the damaged area entirely on 65 and 62 of 432 photographs at seeds 42 and 7 respectively. It flagged 14 and 13 of the 575 good products at seeds 42 and 7 respectively. Across all five products, pooled structural Dice was 86.10% and 86.22%. Giving each damaged image equal weight reduced these scores to 65.15% and 65.56%. The color and component checks were chosen using benchmark comparisons, and the table combines saved stage results. Consider a screw bag. A missing part can affect a large area, while a scratch may cover a few pixels. The combined score can exceed 95% even when many scratches go unnoticed. We need to track complete misses alongside pixel overlap.

The two main fits missed the same 57 damaged photographs across the five products. These include 32 breakfast boxes, 4 screw bags, 13 connectors and 8 bottles. Repeating training alone is unlikely to resolve these shared errors. We need better evidence for the small defects that both fits overlook.

## Earlier experiment on logical defects alone

This experiment focused on pushpins. Imagine a tray where every slot holds one pin. A detector looking for individual pin centers may mistake two touching pins for one. Instead we learn how much pin material normally appears in each slot. Very little suggests an empty slot. Roughly twice the normal amount suggests an extra pin. To highlight a missing pin, we use the area where pins appeared in both halves of the normal examples.

| Product | Pooled logical Dice, seeds 42 / 7 | Mean per defective image, seeds 42 / 7 | Complete misses, seeds 42 / 7 |
|---|---:|---:|---:|
| Juice bottle | 82.18 / 83.79% | 82.36 / 83.41% | 0 / 0 |
| Breakfast box | 85.33 / 83.87% | 81.27 / 81.04% | 0 / 0 |
| Screw bag | 95.61 / 95.35% | 83.46 / 83.48% | 3 / 3 |
| Pushpins | 88.21 / 87.80% | 84.33 / 83.41% | 0 / 0 |
| Splicing connectors | 94.04 / 94.09% | 84.06 / 83.70% | 1 / 0 |
| All images | 90.23 / 90.03% | 83.11 / 83.13% | 4 / 3 |

Repeating the fit produced byte-identical evaluation reports for each seed.

Pushpin pooled Dice rose from 80.85 / 79.67%. Complete misses fell from 4 / 5 to zero across 91 logical cases. False alarms fell from 3 / 10 to zero across 138 good images. Across all five products there were 11 / 13 false alarms on 575 good photographs.

### What made the difference?

The [count experiment](normal_parts/mass_count.py) uses a network trained on amounts measured in normal images. Zero represents an empty slot and adding two measurements simulates a double. A simple threshold on the same measurement achieved identical overlap and predicted pixel counts on every image. The evidence supports measuring the amount in each learned region. It does not show an extra benefit from the count network. Highlighting the entire empty slot scored 84.81 / 84.40%. Restricting the highlight to places seen in both groups of training examples raised that to 88.21 / 87.80%.

The experiment uses the earlier choice of strategy from normal images. Only pushpins qualified because the context, material and mobile inventory checks all declined. When counts look normal, the existing divider check can still highlight missing partitions. We tested the new branch on clean and logically defective images. The later five-product comparison above includes physical damage and combined scores.

### Reproduce the comparison

Run from the repository root with the five product datasets available. The final command reports all comparisons. The selected method is called `neural_repeat`.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.mass_count_check "$seed" "${roots[@]}" > "$out/$seed.json"
done
python -m normal_parts.mass_count_results "$out" | cmp - normal_parts_mass_count_results.json
python -m unittest tests.test_mass_count
python -m normal_parts.mass_count_results
```

## Verified pushpin shape experiment

A broken pin can still occupy its slot. We learned an intact outline from normal pins, aligned it with the surviving piece and checked where material was missing. A second check looks for pin shapes in unusual colors. We also trained a network to reconstruct erased parts as a separate comparison.

Run `python -m normal_parts.component_completion_results` to replay the two outline checks from saved pixel counts on 310 photos per run. The stricter option (`0.5_deep`) improved structural Dice from 69.11% to 76.77% at seed 42 and from 66.47% to 74.27% at seed 7. Complete misses fell from 14 to 8 and from 16 to 11 out of 81 damaged trays. False alarms on good trays stayed at three and one respectively. The more permissive option (`0.5_core`) reached 76.95% and 75.32% but flagged one more good tray in each run.

To regenerate candidate counts, run `python -m normal_parts.component_completion_check SEED ROOT OUTPUT --stage STAGE` with the pushpin dataset root and separate existing output directories for network, missing and tint. The replay applies missing then tint over the previous predictions. Two [integrated fits](SILHOUETTES.md) reproduced the stricter variant across 620 evaluations. Neither lost any previously detected defect. Run `python -m normal_parts.silhouette_progress` to verify that intermediate result.

We then [simulated breaks](SILHOUETTES.md#when-the-intact-outline-fits-backward) on both sides of the learned outline. The system compares the surviving piece with these examples to decide which end broke off. Structural Dice reached 79.32% and 77.70% at seeds 42 and 7. Both full fits matched the expected pixel counts for every photo. The new outlines improved overlap without changing complete misses or false alarms. Eight damaged trays still had no overlap in either run. Run `python -m normal_parts.cut_progress` for that comparison.

The [new end checks](END_PROFILE.md) learn which end of each component should carry a point. Comparing both ends recovered eight and ten missed defects in the two runs. A separate thickness correction narrowed one oversized warning. The full pipeline reproduced all 620 expected pushpin records. Structural Dice reached 81.81% and 80.70% while mean Dice per damaged photo reached 78.37% and 76.85%. One run still missed a foreign object. Run `python -m normal_parts.profile_progress` for that comparison.

The [synthetic texture network and directional alignment](INSERT_OUTLINE.md) helped outline unfamiliar objects more accurately. Both integrated runs reproduced the expected counts across 620 evaluations. Structural Dice reached 83.38% and 82.81%, with no change in misses or false alarms. Run `python -m normal_parts.outline_progress` to verify that intermediate result.

The [thin object and bend checks](THIN_PARTS.md) brought both main pushpin runs above 85% structural Dice. Run `python -m normal_parts.trace_results` for the earlier table and `python -m normal_parts.trace_audit` for all three pushpin starts. The [screw bag transfer experiment](BAG_TRANSFER.md) remains exploratory.

The [color abundance check](COLOR_ABUNDANCE.md) measures which colors are unusually common in one photograph. Both full screw-bag reruns matched the expected pixel counts for every test image. Complete misses fell by two and four respectively. Both runs still missed the same 70 of 432 physical defects across the five products. Run `python -m normal_parts.abundance_progress` for the updated table and totals. This comparison uses verified earlier results on unchanged paths.

### Follow-up on screw-bag reliability

A later check sometimes erased a useful surface warning. [Preserving those
warnings](AGREEMENT.md#does-preserving-independent-surface-warnings-help)
recovered two or three missed defects in each of four training runs. Eight
runs stayed unchanged. Combining predictions still left five misses in the
first group and seven in the fresh group. One extra good bag triggered an
alarm in the fresh group. We kept the earlier shared detector and its
reported scores.

### What changed when we moved the camera view?

In a [one-pixel translation test](AGREEMENT.md#translation-results-on-twelve-retrained-detectors),
all twelve screw-bag detectors flagged more normal validation photos after
the shift. Giving extra weight to predictions that stayed in place raised
fresh-group structural Dice from 78.04% to 79.10%. It also increased complete
physical misses from seven to eight. Some models consistently marked the
same healthy part. We need better evidence about the part itself to correct
those errors. The experiment leaves the shared detector unchanged.

### When the detector counts one screw twice

Two models treated the far end of a healthy screw as a separate part.
[Checking for duplicate detections](AGREEMENT.md#outcome-of-the-duplicate-landmark-correction)
reduced the wrong warning but still missed the dark foreign screw.
[Preserving a separate texture warning](AGREEMENT.md#recovering-a-texture-warning-lost-in-the-final-vote)
recovered 760 of its 1,552 pixels. In a replay, fresh-group structural Dice
rose from 78.04% to 79.60% and complete misses fell from seven to six. The
first group was unchanged. All improvement came from one photo. This
remains below the 85% target and needs an independent test.

## Can the system discover loose parts on its own?

In a [separate experiment](SITE_MOBILE_MATERIAL.md), the system looked for shapes that recur in different places across good photographs. Only screw bags passed the checks for freely moving parts in both runs. It inferred four compact parts and found the expected count in 59 of 60 good validation bags in each run. Counting and comparing these parts alone overlapped 52 or 51 of 137 logical defects. A bag can have all four compact parts and still contain a screw of the wrong length. The five-product results above still use the hybrid detector.

## Progress on automatic discovery

The newer experimental model now recognizes three kinds of layouts from healthy photographs. It finds fixed positions on pushpin trays, movable parts in screw bags and [recurring materials in breakfast boxes](SITE_MATERIAL_CODES.md). The first material check achieved 75.42 / 70.18% pooled logical Dice. [Learning how many objects belong in a compartment and which types go together](SITE_REGION_INVENTORY.md) raised this to 86.11 / 83.03%. It overlapped 79 / 76 of 83 logical defects and raised no warnings on the 102 healthy boxes. Bottles and connectors were declined at both seeds. The separate [presence experiment](SITE_MOBILE_MATERIAL.md#fresh-presence-checks) raised bag logical Dice to 88.88 / 90.22%. These are diagnostic experiments. The hybrid results at the top remain the complete five-product comparison.

[Learning link texture](SITE_SPAN_TEXTURE.md) narrowed six oversized connector warnings in each shared inventory replay. Structural Dice rose from 14.77% and 15.70% to 20.82% and 22.41%. The detector still missed 68 of 85 damaged connectors in each run.

[Estimating a weak component from its partner](SITE_PARTNER.md) recovered nine more damaged connectors in each shared inventory replay. Structural Dice reached 72.75% and 72.83% with brightness localization and 72.52% and 72.63% with neural localization. Both methods still missed 59 of 85 damaged connectors.

The [five-product inventory run through the outline check](SITE_RADIAL_SCALE.md#fresh-five-product-evaluation-through-the-statistical-outline) reached 67.34% and 65.36% pooled structural Dice before the subsequent bag and connector improvements. All five logical and combined targets passed at both seeds.

[Learning repeated parts within each support](SITE_LINK_CELLS.md) reduced structural misses on connectors from 59 to 43 and 44 in the shared inventory model. Pooled structural Dice reached 82.84% and 82.08%. The simpler color check matched the learned model at the second seed.

[Finding unexpected material in the gap](SITE_SPAN_RESIDUAL.md) recovered 12 and 11 more damaged connectors. Structural Dice reached 84.47% and 83.72%. Mean structural Dice per damaged photo remained below 47% in both runs.

[Checking whether a support has spread apart](SITE_EXPANSION.md) raised shared inventory connector structural Dice to 85.82% and 85.58%. Both seeds cleared all three pooled targets on connectors. One large defect accounts for crossing the structural threshold. The model still missed 31 and 32 damaged connectors out of 85.

[Learning occupancy from relative position](SITE_REGION_OCCUPANCY.md) narrowed whole-compartment warnings in the shared breakfast-box model. Paired structural Dice rose to 81.21% and 76.60%. Both seeds outperformed the circular comparison and preserved the original logical predictions. The number of completely missed defects stayed unchanged.

[Comparing local contrast with the whole material](SITE_REGION_CONTRAST.md) raised breakfast-box structural Dice to 86.21% and 79.72% in paired replays. Seed 7 still missed parts of several large mixtures.

[Checking the spread of exchanged materials](SITE_REGION_SPREAD.md) raised breakfast-box structural Dice to 86.92% and 86.19% in paired replays. Both runs still missed most of the 75 smaller defects.

[Separating the expected and bent paths](SITE_AXIS_PATHS.md) raised pushpin structural Dice to 83.83% and 84.49%. Three of 81 damaged photos still had no overlap in each run.

[Growing a color warning from its most unusual pixels](SITE_COLOR_EXTENT.md) raised screw-bag structural Dice to 62.83% and 64.54%. The check recovered two previously missed photos in both runs. Screw bags remain furthest from the 85% structural target.

[Checking whether a pair explains the visible material](SITE_SPAN_AGREEMENT.md) reduced false alarms on healthy bags from 10 to 4 and from 5 to 2. Structural Dice reached 67.81% and 66.66%. Both runs still missed 15 damaged bags.

[Looking for gaps in normally textured rims](SITE_ARC_TEXTURE.md) recovered three damaged bags per run. Both pooled structural scores across all five products now exceed 85%. Seed 7 clears the target by only 0.022 percentage points. Neither screw bags nor pushpins pass their own structural target.

[Reviewing faint repeating textures](SITE_DIM_SPAN.md) recovered one extra part in both runs and raised screw-bag structural Dice to 69.53% and 68.52%. A stricter direct check matched the real-photo gain. Both approaches missed most simulated additions.

[Learning when surface texture is missing](SITE_SMOOTH_SPAN.md) raised screw-bag structural Dice to 71.59% and 70.91%. It refined three existing warnings per run. Both runs still missed 11 damaged bags.

[Learning where rim color changes](SITE_RIM_COLOR.md) raised screw-bag structural Dice to 72.84% and 72.11%. It recovered one missed patch and narrowed one broad warning per run. A direct color comparison recovered most of the gain.

[Checking for attachments using brightness profiles](SITE_END_PROFILE.md) raised screw-bag structural Dice to 74.02% and 73.15%. Both runs missed nine damaged bags. The learned check preserved logical predictions while allowing smaller warnings to be reviewed.

[Comparing color and texture with healthy patches](SITE_PATCH_MEMORY.md) raised screw-bag structural Dice to 75.39% and 76.54%. Both runs missed eight damaged bags. The detector narrowed oversized warnings without changing healthy or logical predictions.

[Keeping missing parts within their learned compartments](SITE_CONSTRAINED_BREAK.md) raised pushpin structural Dice to 85.059% and 85.415%. The shared inventory model now clears 14 of 15 pooled targets at both seeds. Screw-bag structural Dice remains below 85%.

[Following faint color beside a detected object](SITE_COLOR_FRINGE.md) raised pushpin structural Dice to 85.754% and 86.098%. The result stayed above 85% after removing any single photo. All additional overlap came from one annotation that included a reflection.

[Keeping the outline attached to an opening](SITE_ANCHORED_BAND.md) raised screw-bag structural Dice to 76.556% and 77.417%. It corrected one oversized ring in both runs. Eight damaged bags still had no overlap.

[Calibrating texture scores for dark patches](SITE_CONDITIONAL_WAVE.md) recovered two previously missed screw-bag defects per run with unchanged healthy and logical predictions. Structural Dice reached 77.285% and 78.139%. Six of 82 damaged bags still had no overlap in each run.

[Trimming shallow extensions of tear warnings](SITE_OUTLINE_CORE.md) raised screw-bag structural Dice to 77.904% and 78.769%. Seven outlines improved and three worsened. The increase persisted when excluding the largest correction.

[Learning the outline of a faint object](SITE_DIM_MASK.md) raised screw-bag structural Dice to 78.192% and 79.053%. All of the gain came from one object. Uniformly widening the same warning reduced Dice.

[Recognizing an unusually short extra part](SITE_SHORT_EXTRA.md) raised screw-bag structural Dice to 78.712% and 79.956%. One extra screw accounts for the gain. Complete structural misses fell to five in the first run and remained at six in the second.

[Checking for exposed background and unusual texture together](SITE_OPENING_REVIEW.md) recovered a tear previously missed by both runs. Screw-bag structural Dice rose to 79.426% and 80.643%. Four and five damaged bags still had zero overlap.

[Learning where material is missing along a shaft](SITE_SURFACE_LOSS.md) recovered two previously missed screw-bag defects per seed. Structural Dice reached 79.702% and 80.890%. Two and three of the 82 damaged bags still had zero overlap.

[Rechecking disputed lengths after rotation](SITE_TURN_REVIEW.md) removed two healthy alarms per seed without changing any defect masks. Screw-bag structural Dice rose to 80.413% and 81.571%. Mean Dice on damaged bags stayed unchanged.

## Can one damage scoring rule transfer between products?

In the [four-product training experiment](SITE_POOLED_PATCH.md), we trained the scoring network on four collections and estimated normal ranges from healthy photos of the fifth. We rotated the held-out product through all five collections. Matching artificial defects to their original pixels improved mean structural Dice from 1.94% to 3.88% and from 1.89% to 3.62%. These are standalone experimental results. The network still missed most real damage and raised more healthy alarms with the revised training. We kept the inventory results unchanged.

## Can an independent neural check help when the inventory leaves a photo blank?

The [color and location review](SITE_PALETTE_AGREEMENT.md) recovered a small red mark on bottle 009 at seed 42. The number of completely missed physical defects fell from 19 to 18 out of 432 without a new healthy alarm. Mean combined Dice rose from 79.87% to 79.95%. Seed 7 already found that mark and kept its previous results. In a separate probe, five network starts pointed to the same defect, but only two produced a score above the healthy peak threshold. These are paired experiments and the main inventory table remains unchanged.

## Learning stable color patterns

The [spatial color check](SITE_CHROMA_FIELD.md) found the unusual material in breakfast box 038 in both runs and the foreign object in 012 in the run that missed it. On 038 the neural outline reached 83.57% and 80.91% Dice. The paired replay reduced complete structural misses across all five products from 19 and 20 to 18 in each run, with no additional healthy alarms. The test did not alter the other four products. The check abstained on pushpins. These figures use the inventory baseline without the separate bottle review.

Applying the [two reviews together](SITE_CHROMA_FIELD.md#combining-the-two-reviews) gave 80.033% and 79.652% mean combined Dice across individual defective photos. Only one training start passed 80%. Structural misses fell to 17 and 18 of 432, with no additional healthy alarms. This is a separate paired replay.

The [learned direction review](SITE_PROFILE_DIRECTION.md) corrected a case where both runs followed the same screw twice. It recovered 691 and 714 of 880 missing-tip pixels. The two replays now overlap 136 and 135 of 137 logical bag defects. A separate healthy direction comparison showed mixed results across seeds.

The [competing component review](SITE_PROFILE_INTERFERENCE.md) temporarily hides neighboring compact parts before measuring uncertain endpoints. It recovered logical screw bags 027 and 098 at seed 7. That replay now overlaps all 137 logical bags. Seed 42 still misses 052 because matching observations across reflections collapsed three components into one.

The [joint matcher](SITE_JOINT_PROFILES.md) kept three component identities separate across reflections. Both replays now overlap all 137 logical bags. Mean combined Dice per defective bag reached 80.259% and 80.432%. The first run overlaps all 561 logical cases across five products. The second still misses two breakfast boxes. These estimates await a fresh fit.

The [crop inventory network](SITE_CROP_INVENTORY.md) learned a stable two-to-one split from unlabeled groups of fruit pictures. It improved three breakfast box outlines at both seeds. The five-product replay now overlaps 561 and 560 of 561 logical cases. The earlier [misplaced texture checkpoint](SITE_MISPLACED_TEXTURE.md#fresh-verification) reproduced its aggregate results in a fresh five-product evaluation.

The [material boundary review](SITE_MATERIAL_BOUNDARY.md) improved six breakfast boxes and recovered the last zero-overlap logical case. Both replays now overlap all 561 logical defects. Of the 33 and 32 logical cases below 50% Dice, 25 in each run are splicing connectors. The boundary review leaves physical damage detection unchanged. Fresh five-product verification remains pending.

[Learning how far a connector extends beyond its wire](SITE_PAIR_MARGINS.md) improved all 21 changed logical photos at both seeds. Mean logical Dice across all 108 connector cases rose to 81.023% and 80.699%. Five cases remain below 50% in both runs. Each has only one visible body. The five-product replay estimates 91.033% and 90.593% pooled combined Dice pending fresh verification.

[Following the loose wire to a missing partner](SITE_LOOSE_ENDS.md) improved all 12 missing connector outlines at both seeds. All 108 logical connector photos now exceed 50% Dice. Directly copying the visible attachment was nearly as effective. The replay leaves eight and seven weak logical photos across five products, all screw bags except for one bottle in each run.

[Checking for a single part seen from both ends](SITE_SINGLE_PROFILE.md) corrected screw bag 082 at seed 7. Its Dice rose from 0.07% to 94.68%. The entire pooled gain came from this one photo. The [earlier joint matching checkpoint](SITE_JOINT_PROFILES.md#fresh-verification) reproduced its reported aggregate results in a fresh five-product run.

[Learning absence by hiding components](SITE_PROFILE_ERASURE.md) replaced the reversed-segment and minimum neural area checks in the single-part decision. Both runs scored all 60 held-out synthetic deletions above their equally dim controls. At the selected thresholds they flagged 51 and 47 deletions, with no dim controls flagged. The real-bag replay preserved the previous Dice estimates. A separate texture check is still needed.

[Learning how to combine texture and visibility](SITE_PROFILE_TEXTURE.md) removed the separate texture threshold from the missing-part review without changing the replayed Dice scores. The new classifier recognized 55 of 60 simulated deletions on maps at each seed, falling to 47 and 44 when we edited photographs before extracting features. A separate classifier initialization still confused one damaged part with an absent one.

[Training with edits to photographs](SITE_PROFILE_PHOTOS.md) improved detection of complete simulated removals from 47 and 44 to 55 and 48 out of 60. The improvement persisted with a different background and softer boundaries. Real-bag Dice was unchanged. Two additional classifier starts still confused damaged parts with missing ones.

[Searching jointly for screw direction and endpoint](SITE_ENDPOINT_SEARCH.md) improved two logical screw bag photos in the first run and one in the second. Estimated mean logical Dice per affected bag rose from 80.650% to 81.357% and from 82.006% to 82.223%. These estimates reuse earlier detections and await a fresh five-product evaluation.

[Searching all directions with calibrated starting points](SITE_ENDPOINT_CIRCLE.md) reduced tip error under simulated position shifts in both runs. The review retained both existing proposals at seed 42. At seed 7 it proposed a correction on bag 022 and improved the outline on 037. The full detector evaluation is pending.

[Learning the exposed surface between repeated items](SITE_GAP_CONTEXT.md) recovered three damaged breakfast boxes at both seeds. Mean structural Dice rose from 49.575 / 47.048% to 51.330 / 48.803%. The direct brightness control matched the improvement. Requiring overlapping neural evidence rejected three healthy bottle alarms seen with the network alone. These are replay results pending a complete run.

[Learning how normal texture depends on position inside an item](SITE_ITEM_CONTEXT.md) recovered three and five missed breakfast boxes in a regional replay. Mean structural Dice reached 53.560 / 52.535% with 21 of 90 damaged boxes still missed in each group. The competing vote without position found an extra damaged box per group but flagged one and four healthy boxes. A [fresh run of the earlier local endpoint search](SITE_ENDPOINT_SEARCH.md#fresh-verification-on-screw-bags) reproduced its screw bag scores.

The [completed local endpoint evaluation](SITE_ENDPOINT_SEARCH.md#complete-five-product-verification) verified all 15 pooled targets at both seeds. Combined Dice reached 91.183 / 91.020%, with 76.599 / 76.206% mean combined Dice per defective photo. Neither run flagged a healthy photo. These results precede the full-circle and surface reviews.

In a separate [held-out product experiment](SITE_TRANSFER_RESIDUAL.md), four products trained a shared neural classifier and the fifth supplied healthy reference examples. Growing connected outlines improved combined Dice from 11.32 / 9.58% to 24.94 / 25.25% without additional healthy alarms. This standalone method still misses most logical inventory changes. It remains separate from the hybrid detector.

The [patch matching experiment](SITE_PATCH_MATCH.md) raised standalone held-out combined Dice from 24.94 / 25.25% to 30.66 / 30.84% by combining appearance matches anywhere with nearby matches. Healthy alarms rose from 12 / 11 to 18 / 13. Screw bags remained below 1% combined Dice. Separately, the [fresh breakfast box evaluation](SITE_GAP_CONTEXT.md#fresh-verification-on-breakfast-boxes) confirmed the three recovered damaged boxes per run.

[Counting recurring patch types](SITE_PATCH_INVENTORY.md) raised standalone combined Dice from 30.14 / 29.41% with an equal-width matching control to 34.74 / 35.20%. The network overlapped 42 / 37 logical pushpin cases compared with two per run, but also flagged 22 healthy trays per run. Only one logical screw bag overlapped per run. Patch area remains a poor substitute for individual object counts.

[Counting connected regions](SITE_PATCH_INVENTORY.md#does-separating-connected-regions-fix-the-counting-problem) improved standalone breakfast box localization but reduced combined Dice across all five to 32.21 / 32.36%. Both counting approaches overlapped only one of 137 logical screw bags per run. The separate hybrid runs confirmed [69 of 90 damaged boxes](SITE_ITEM_CONTEXT.md#fresh-verification-on-275-breakfast-boxes) and [all 137 logical screw bags](SITE_ENDPOINT_CIRCLE.md#fresh-verification-on-341-screw-bags) with no healthy alarms in those categories.

The [full-circle hybrid run](SITE_ENDPOINT_CIRCLE.md#complete-five-product-verification) passed all 15 pooled thresholds at both seeds with 91.183 / 91.027% combined Dice and no healthy alarms. This precedes the gap and item reviews.

[Cross-product crop recognition](SITE_CROP_IDENTITY.md) improved retrieval of rotated and shifted regions. Even perfect selection of the available whole regions could touch only 27 of 137 logical screw bags. Combining direct matches with the shared patch classifier on collections with stable counts raised combined Dice to 37.50 / 37.54% but reduced structural Dice and increased healthy alarms. This remains a separate experiment.

[Learning regions from healthy variation](SITE_EXPECTED_REGIONS.md) allowed the standalone network to mark locations even when no object was visible. With wider context and leave-one-out calibration, pooled structural Dice rose from 14.77 / 13.56% to 21.88 / 20.83%. Breakfast boxes drove the gain. Combined Dice declined on the other four products in both runs, so the default remained unchanged.

The [completed gap-context evaluation](SITE_GAP_CONTEXT.md#complete-five-product-verification) passed all 15 pooled targets in both runs. It overlapped 367 / 364 damaged products, three more per run than the preceding checkpoint. Combined Dice reached 91.199 / 91.043%, with zero healthy alarms.

The separate [grid resolution study](SITE_GRID_RESOLUTION.md) measured a 70.10% ceiling on mean structural Dice at 32 by 32 and 90.89% at 128 by 128. Averaging the fine classifier scores before calibration recovered 83 / 57 more defective photos than using fine peaks directly. Trimming the resulting warnings with fine detail improved mean structural Dice but reduced pooled Dice.

[Complementary region training](SITE_COMPLEMENT.md) improved standalone local logical Dice over untrained filters. A mixed-photo check found that the network could keep its total stable even when the image composition was disrupted. Restricting filters to disjoint patches reduced this effect but left logical screw-bag localization below 0.1%. Adding local predictions on agreement when the patch detector was silent recovered 25 / 45 defects at the cost of 16 extra healthy alarms per run.
