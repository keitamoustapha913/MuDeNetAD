# Does local color help the five-product inspector?

The [local color detector](SHARED_LOCAL_PALETTE.md) touched damage in 136 photos per run. Most of those defects were already visible to the main inspector. The practical question is whether the color network finds *additional* damage or draws a more accurate outline.

## How to compare the two outlines

Imagine tracing a stain with two pens. The first outline is the inspector's prediction. The second comes from the color network. Coloring everything under either pen can include a reflection far from the actual stain.

We measured six alternatives against the same frozen predictions.

* **Union** keeps every pixel from either outline.
* **Empty** accepts the color outline only on photos where the inspector marked nothing.
* **Touch** keeps only connected color regions that overlap the inspector's prediction.
* **Agreement** further requires each added pixel to pass the direct local color check.
* **Confident** instead requires a high network score in a touching region.
* **Edge** limits confident additions to a one-pixel neighborhood around the original outline, including diagonal neighbors.

The last four methods preserve every original pixel and leave blank predictions blank. They cannot raise a new alarm on a healthy photo. They can still enlarge a false alarm or extend a correct outline in the wrong direction.

## Learning confidence from healthy photos

The [network](normal_parts/shared_palette_refine.py) uses the same healthy reference, training and validation procedure as the local color study. For each product and seed we took the next 48 healthy training photos, after the first 96, and made eight simulated examples per photo. These examples include both clean crops and artificial marks.

The interiors of simulated marks were easy to predict. Calibrating on all predicted pixels gave thresholds close to zero in a pilot. Instead we consider only positive predictions next to a rejected pixel in the synthetic examples. We choose the lowest positive score that gives at least 95% precision on these boundary pixels, keeping ties together. If no threshold qualifies, no confident pixels are added. This target applies only to the artificial examples. It does not guarantee 95% precision on real damage.

## Evaluation

Pairs show seeds 42 and 7. We average each product's reported percentage with equal weight. Pooled scores include healthy false positives. Mean physical Dice gives each damaged photo equal weight within its product. Counts sum over all five products.

| Method | Pooled structural Dice | Mean physical Dice | Physical hits of 432 | Healthy alarms of 575 |
|---|---:|---:|---:|---:|
| Prior | 86.986 / 87.029% | 75.662 / 74.877% | 416 / 413 | 7 / 7 |
| Union | 86.737 / 86.843% | 75.757 / 75.000% | 416 / 414 | 10 / 10 |
| Empty | 86.946 / 87.000% | 75.662 / 74.881% | 416 / 414 | 10 / 10 |
| Touch | 86.856 / 86.935% | 75.758 / 74.995% | 416 / 413 | 7 / 7 |
| Agreement | 86.996 / 87.046% | 75.776 / 75.012% | 416 / 413 | 7 / 7 |
| Confident | 86.874 / 86.940% | 75.704 / 74.975% | 416 / 413 | 7 / 7 |
| **Edge** | **87.002 / 87.046%** | **75.717 / 74.959%** | **416 / 413** | **7 / 7** |

Accepting color warnings on blank photos recovered one bottle in seed 7 and added three healthy alarms per run. Confidence alone still allowed large extensions. Restricting growth to one pixel improved pooled structural Dice by about 0.017 percentage points in each run. Agreement had the best mean physical Dice of these alternatives, but it worsened more individual physical outlines and reduced pooled logical Dice on breakfast boxes.

We favor Edge for further testing because it improved 45 / 43 physical outlines and worsened 14 / 14. It improved 14 logical outlines and worsened two per run. All 561 logical hits remained. The mean physical Dice gain from Agreement was larger, so the tradeoff depends on the metric.

| Product | Edge logical Dice | Edge structural Dice | Edge combined Dice | Edge mean physical Dice |
|---|---:|---:|---:|---:|
| Juice bottle | 86.898 / 86.297% | 86.731 / 86.536% | 86.879 / 86.330% | 76.516 / 75.184% |
| Breakfast box | 88.814 / 87.363% | 89.110 / 88.995% | 88.899 / 87.754% | 71.114 / 68.844% |
| Screw bag | 96.331 / 96.393% | 85.733 / 85.862% | 96.118 / 96.180% | 77.226 / 76.818% |
| Pushpins | 86.732 / 86.828% | 85.067 / 85.269% | 86.708 / 86.804% | 80.283 / 80.445% |
| Splicing connectors | 92.495 / 92.504% | 88.370 / 88.569% | 92.269 / 92.289% | 73.448 / 73.505% |

All 15 pooled thresholds still pass. Breakfast-box structural Dice fell slightly in both runs and pushpin structural Dice fell in seed 7. No product reached 85% mean physical Dice. We leave the main inspector unchanged. The grid, overlap rule, precision target and growth limit remain engineered. The benchmark informed these choices and does not establish generalization.

A repeat fit using cached annotation masks, a separate connected-region implementation and a pixel recount reproduced all 70 metric rows and 60 change rows.

## Reproduction

The [frozen predictions](shared_palette_prior.txt.xz) contain the earlier inspector's binary outputs for 1,568 photos per seed. They contain no source images or ground-truth masks. Each text row stores product, seed, relative test path and a hex-encoded packed bit array in row-major order. Paths identify previous predictions for replay. The model never receives these paths. Running on new images requires the previous inspector's prediction for each image.

We used the published selections from the [bottle](SHARED_FRAGMENT_MATCH.md), [box](SHARED_STROKE_DETAIL.md), [bag](SHARED_OCCUPANCY_NET.md), [pin](SHARED_CURVATURE.md) and [connector](SHARED_TILE_REVIEW.md) studies. The pin detector was refitted and the other predictions were assembled from saved outputs. All ten prior metric rows match their earlier reports. This replay measures the added review without retraining the whole inspector.

Run from the repository root with the five datasets unpacked.

```bash
.artifacts/vision/bin/python -B -m normal_parts.shared_palette_refine_report \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_palette_refine.txt -
```

The [report](shared_palette_refine.txt) gives the boundary cutoff in logit units. Metric rows list pooled logical Dice, logical hits, pooled structural Dice, physical hits, pooled combined Dice, healthy alarms and mean structural Dice per damaged photo. Change rows count logical improvements, logical regressions, physical improvements and physical regressions against the prior. Ties are omitted.
