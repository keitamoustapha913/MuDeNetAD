# Can texture reveal a faint extra object?

The [outline study](SHARED_SILHOUETTE_COMPLETION.md) left three large screw bag defects completely untouched in both runs. Together photos 075, 068 and 067 account for 19,381 annotated pixels. The objects in these photos include weak reflections and overlaps. A color can be familiar yet look unexpected when paired with a particular surface texture.

## Teaching a network which measurements belong together

The [new model](normal_parts/shared_texture_consistency.py) looks at brightness, two color differences, contrast at four scales and three kinds of edge response. For each of these ten measurements it records the mean and spread over two neighborhood sizes, giving 40 numbers per location.

Take two patches from healthy photos. Keep the colors of the first and borrow the contrast measurements of the second. Both groups of numbers came from real products. Their combination may look unusual. A small neural network learns to distinguish intact groups from groups mixed this way. This trains it to score local relationships without using defect masks or product names.

The same procedure trains a separate model per collection on the first 96 healthy photos. All healthy validation photos and the training photos set each method's limit. We test four scores.

* **Joint** uses the network score above its 99th training percentile.
* **Distance** measures how unusual the same 40 measurements are relative to the healthy mean and covariance, with the same percentile rule.
* **Texture** looks for fine detail away from dark regions, bright highlights and places with frequent strong texture. The 97th percentile of training brightness sets the highlight cutoff.
* **Weighted** uses the joint network to reduce the contribution of texture that looks familiar.

Each check closes small gaps, sums the scores within connected regions and returns only the strongest region if it beats the largest healthy score. Input photos are resized to 640 by 440 and scores are measured every four pixels. The filter thresholds, scoring formulas and patch sizes were chosen manually. Development used benchmark failures, so this is a retrospective experiment.

## How much damage can the texture filter see?

The [audit](shared_texture_consistency_audit.txt) measures how many annotated pixels remain available before the final choice of region. It includes every structural photo. The last column counts photos with any surviving damage after closing small gaps. This is an upper bound on hits for the texture branch. Joint and distance operate on the full image.

| Product | Annotated pixels | After position filter | After brightness filter | After texture and closing | Possible hits |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 493,257 | 47,584 | 33,331 | 11,724 | 22 of 94 |
| Breakfast box | 1,447,627 | 89,255 | 88,169 | 46,468 | 34 of 90 |
| Screw bag | 148,078 | 125,144 | 47,959 | 34,360 | 62 of 82 |
| Pushpins | 32,867 | 0 | 0 | 0 | 0 of 81 |
| Splicing connectors | 259,765 | 0 | 0 | 0 | 0 of 85 |

For 075, 068 and 067 the final candidate regions retained 7,468 of 9,439, 2,173 of 4,985 and 3,391 of 4,957 defective pixels respectively. The brightness filter alone removed over half of the defective pixels on 068. Learning when and where to apply a texture check is a higher priority than tuning its final warning cutoff. No cutoff can restore evidence already excluded.

## Independent surface results on all five products

Each pair shows seeds 42 and 7. A hit means at least one predicted pixel overlapped the actual damage. These results measure each method working alone. The comparison with a covariance distance uses the same inputs and training photos.

| Product | Joint structural Dice | Distance structural Dice | Joint hits | Joint healthy alarms |
|---|---:|---:|---:|---:|
| Juice bottle | 6.318 / 6.538% | 2.876 / 2.876% | 12 / 11 of 94 | 1 / 0 of 94 |
| Breakfast box | 5.223 / 1.654% | 0 / 0% | 8 / 2 of 90 | 1 / 0 of 102 |
| Screw bag | 27.584 / 34.294% | 19.141 / 19.141% | 16 / 17 of 82 | 1 / 1 of 122 |
| Pushpins | 17.920 / 24.679% | 4.086 / 4.086% | 26 / 27 of 81 | 15 / 0 of 138 |
| Splicing connectors | 14.415 / 12.583% | 6.347 / 6.347% | 11 / 11 of 85 | 0 / 1 of 119 |

Joint beat covariance distance on structural Dice for every collection in both runs. It found some damage on 73 / 68 of 432 photos. False alarms on pushpins varied sharply. The network has learned useful local relationships, but this evidence is too weak to replace the [main inspector](FIVE_PRODUCT_PROGRESS.md#shared-inspector-results).

## What did the new checks add to the standalone screw bag detector?

We reloaded the earlier inventory masks, reconstructed the linear outline with its margin and checked the previous scores. Each new method could act only on a previously silent photo.

| Check added | Structural Dice | Physical hits of 82 | Mean structural Dice | Healthy alarms of 122 |
|---|---:|---:|---:|---:|
| None | 50.875 / 51.818% | 33 / 35 | 29.397 / 30.322% | 1 / 0 |
| Joint | 51.012 / 51.829% | 35 / 37 | 30.399 / 31.313% | 2 / 1 |
| Distance | 50.630 / 51.573% | 33 / 35 | 29.397 / 30.322% | 2 / 1 |
| Texture | 55.673 / 56.460% | 35 / 37 | 30.926 / 31.851% | 1 / 0 |
| Weighted | 53.923 / 55.440% | 37 / 38 | 31.919 / 32.459% | 1 / 1 |

Texture alone gave the highest pooled structural Dice and preserved every logical and healthy prediction. It recovered 3,391 of 4,957 defective pixels on 067 and 7,468 of 9,439 on 075. It highlighted 19,056 pixels across both, of which 10,859 were correct. Logical Dice stayed at 90.698 / 89.669% and combined Dice reached 90.111 / 89.078%. This still leaves 47 / 45 damaged bags completely missed.

Neural weighting improved the mean score per photo and recovered 050 in both runs. It highlighted the wrong area on 064 in both runs and introduced one healthy alarm in seed 7. Neither method recovered 068. The simple texture comparison is the stronger baseline for the pooled targets. Its limited spatial coverage makes it unsuitable as the only surface check.

## Reproduction

Rebuild the previous masks following the [outline cache instructions](SHARED_SILHOUETTE_COMPLETION.md#reproduction), then run these commands from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag .artifacts/five/pushpins .artifacts/five/splicing_connectors)
python -B -m normal_parts.shared_texture_consistency_report verify .artifacts/outline.npz "${roots[@]}"
python -B -m normal_parts.shared_texture_consistency_audit verify "${roots[@]}"
```

The [results](shared_texture_consistency_results.txt) list product, seed, evaluation mode, method, logical Dice, logical hits, structural Dice, physical hits, combined Dice, healthy alarms and mean Dice per damaged photo. Support rows record the fraction of the image eligible by position and the brightness cutoff. Change rows give method, group, zero-based photo index, annotated pixels, previous overlap and area, then new overlap and area. Audit rows list total annotation, position, brightness, texture and closed texture counts in order.
