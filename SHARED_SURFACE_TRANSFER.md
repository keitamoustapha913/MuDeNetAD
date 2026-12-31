# Can one surface classifier work across five products?

The earlier [surface edge check](SHARED_COMPLETION.md#learning-how-edges-change-around-local-damage) only ran on breakfast boxes. Its selector compared two or more candidate regions. On the other four products the discovery network found one recurring region, and the selector discarded it before learning began.

The [shared classifier](normal_parts/shared_edges.py) learns from all six regions, two in breakfast boxes and one in each other product. There is one set of classifier weights per training seed across all products. Each product still needs healthy reference photos for region discovery and score calibration. The classifier receives no product names, region coordinates or defect labels.

## Training and evaluation

1. Set aside every fifth sorted normal training photo before learning regions. Keep the normal validation set separate.
2. Learn which locations change together on the remaining images. Keep all recurring regions returned by the existing discovery procedure, including lone candidates.
3. Draw 768 patches per region and simulate dents or splits. Sample the same locations on both the original and the altered patch. This prevents a different crop boundary or a different location from revealing which class a sample belongs to.
4. Pool the paired examples. Train a small neural classifier to distinguish healthy and altered appearances using color, detail and edge directions at several scales. The features and synthetic edit procedures are engineered.
5. Repeat with each product excluded from classifier fitting. These five separate fits test transfer to products absent from classifier training. Their region discovery and calibration still use normal target photos.

## What the classifier recognized in controlled tests

The [paired comparison](normal_parts/shared_edge_transfer.py) uses 256 new simulated edits per region on validation photos. The table gives balanced accuracy at a score cutoff of zero and the percentage of times an edited point scored higher than its clean counterpart. Locations in the same patch are correlated and may repeat. These are sample counts, not independent defect cases or pixel Dice.

| Region | Trained on all products (%) | Product excluded (%) | Edited point ranked higher with product excluded (%) |
|---|---:|---:|---:|
| Juice bottle | 86.83 / 86.61 | 65.81 / 67.82 | 86.02 / 85.83 |
| Breakfast box, first | 93.38 / 93.53 | 66.55 / 63.79 | 84.30 / 79.10 |
| Breakfast box, second | 90.76 / 91.34 | 53.88 / 53.65 | 75.66 / 76.75 |
| Screw bag | 89.98 / 90.45 | 80.86 / 73.70 | 89.11 / 86.47 |
| Pushpins | 91.23 / 91.54 | 82.03 / 84.73 | 93.39 / 94.37 |
| Splicing connectors | 90.88 / 85.50 | 55.46 / 50.85 | 91.20 / 83.94 |

Pairs show seeds 42 and 7. Both use the same training samples. For connectors at seed 7 the excluded classifier called only 263 of 8,192 clean points healthy. It nevertheless ranked the edited point higher in 6,876 pairs. This suggested that the absolute score shifted on the unseen material.

## Real damage in the test images

The shared network scores a grid at three-pixel intervals. We average positive responses over neighborhoods three and nine cells wide. A proposal follows the connected area above 30% of the peak, clipped to its region. The [evaluation](normal_parts/shared_edges_results.py) compares five policies.

- **Validation** requires a peak above the highest healthy validation peak for that region and scale.
- **Both** also requires it to exceed the maximum on the reserved training photos.
- **Scales** requires both neighborhood sizes to clear both maxima in the same region.
- **Stable** additionally raises each threshold by the difference between the two calibration maxima.
- **Agreement** requires both classifiers to pass the scales check on the same photo. It does not require the proposed outlines to overlap.

For each policy we keep the strongest qualifying peak relative to its cutoff. The following measurements count only predictions by the new stage on the 432 structurally damaged photos. The alarm count covers all 575 healthy photos.

| Shared classifier policy | Damaged photos with overlap | Mean structural Dice (%) | Healthy alarms |
|---|---:|---:|---:|
| Validation | 46 / 36 | 5.73 / 5.26 | 5 / 11 |
| Both | 46 / 36 | 5.73 / 5.24 | 5 / 9 |
| Scales | 32 / 30 | 4.48 / 4.62 | 1 / 1 |
| Stable | 28 / 22 | 4.06 / 3.43 | 0 / 0 |
| Agreement | 26 / 26 | 3.97 / 4.15 | 0 / 0 |

With agreement the two runs each overlapped seven bottles, four boxes, twelve screw bags, zero pushpin trays and three connectors. Every one of those defects already had an earlier prediction. Appending this check or the stable policy added no structural coverage. Replacing the preceding surface classifier lost the three / five breakfast box detections it had recovered. We therefore retain the previous baseline.

These are retrospective development comparisons. A point on a simulated edit is a much easier test than locating an unknown defect in an entire product. The controlled exercise overstates the usefulness of the shared classifier on real images.

## Calibrating on a new product

We ran a separate [calibration test](normal_parts/shared_edge_calibration.py). With the target product excluded from classifier fitting, we generated new edits on the reserved fifth of that product's normal training set. For each region we selected the score cutoff with the most correct decisions on these balanced samples. We evaluated that cutoff on the earlier validation pairs. Independently generated counts at zero matched in every region at both seeds.

| Region | Before calibration (%) | After calibration (%) |
|---|---:|---:|
| Juice bottle | 65.81 / 67.82 | 77.21 / 75.84 |
| Breakfast box, first | 66.55 / 63.79 | 75.05 / 70.17 |
| Breakfast box, second | 53.88 / 53.65 | 66.13 / 66.58 |
| Screw bag | 80.86 / 73.70 | 81.19 / 77.97 |
| Pushpins | 82.03 / 84.73 | 82.94 / 85.74 |
| Splicing connectors | 55.46 / 50.85 | 81.04 / 78.80 |

This improved point classification in all twelve comparisons. The calibration uses examples of the same kinds of simulated damage. Its accuracy cannot be interpreted as real defect localization. The real-image check uses maxima from healthy photos because it searches thousands of points per photo.

We also excluded each evaluated product from classifier training for real-image testing. Requiring both healthy cutoffs on at least one scale found part of 24 / 24 damaged products and raised 24 / 11 healthy alarms. Requiring agreement reduced the alarms to zero while finding only 9 / 9 damaged products. The corresponding runs with all five products in training found 26 / 26. The evidence supports keeping examples of the target material in classifier training.

## Where could the classifier have seen the damage?

The pushpin result exposed a problem before classification. The [coverage check](normal_parts/shared_edge_coverage.py) intersected the original regions with the structural annotations after discovery. Even a perfect classifier restricted to one candidate region per photo could touch only 39 of 81 damaged pushpin trays. The original region covered 28.06% of each image but only 7.89% of the defective pixels.

A freely moving part can pass through an individual location infrequently. We [measured occasional changes](normal_parts/rare_surface.py) by computing the 95th percentile of each location's color difference from its usual color across normal training photos. We ranked locations by this value and selected exactly as many pixels as the original regions covered. We also tested combining the original regions with locations selected by Otsu's threshold on this variability measure.

| Product | Original image area (%) | Damage pixels inside original regions (%) | Damage pixels inside same area ranked by occasional change (%) | Damage pixels inside expanded union (%) |
|---|---:|---:|---:|---:|
| Juice bottle | 38.00 | 99.00 | 93.13 | 99.12 |
| Breakfast box | 64.98 | 99.08 | 98.74 | 99.39 |
| Screw bag | 67.93 | 99.27 | 99.74 | 99.27 |
| Pushpins | 28.06 | 7.89 | 39.67 | 52.50 |
| Splicing connectors | 92.94 | 67.67 | 76.20 | 70.11 |

This table uses the union of original regions, which matters on two breakfast box photos that span both regions. The same-area alternative covered at least one defective pixel on 70 of 81 damaged pushpin trays. The expanded union reached 77 but occupied 56.45% of the image. On connectors the same-area alternative reached 85 of 85 photos, up from 82. The alternative lost coverage on bottles. These measurements describe the area available to inspect. They give no evidence yet of a higher final Dice score with the alternative regions.

## Reproduction

Use the five dataset directories in the order shown. Run with one CPU thread for numerical consistency. The classifier weights depend on the ordering of the pooled training samples.

```bash
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m normal_parts.shared_edge_transfer "${roots[@]}"
python -m normal_parts.shared_edge_calibration "${roots[@]}"
python -m normal_parts.shared_edge_coverage "${roots[@]}"
python -m normal_parts.rare_surface "${roots[@]}"
python -m normal_parts.shared_edges "${roots[@]}"
python -m normal_parts.shared_edges --exclude "${roots[@]}"
python -m normal_parts.shared_edges_results --standalone "${roots[@]}"
python -m normal_parts.shared_edges_results --exclude --standalone "${roots[@]}"
python -m normal_parts.shared_edges_results --replace "${roots[@]}"
python -m normal_parts.shared_edges_results "${roots[@]}"
python -m unittest tests.test_shared_edges tests.test_surface_coherence tests.test_change_regions
```

The collectors print JSON. The recount uses the tracked [pooled](normal_parts_shared_edges_results.json) and [excluded](normal_parts_shared_edges_excluded.json) observations. The default adds proposals only to empty prior masks. The replacement comparison removes the previous surface edge stage. Both comparisons reuse earlier pixel counts. The standalone comparison uses the real annotations and only the new classifier's observations.

## Do different search regions improve localization?

The earlier coverage experiment measured how many annotated pixels were available to inspect. The [localization experiment](normal_parts/edge_search.py) checks whether the same neural classifier recognizes damage in those locations. It uses every product and both optimizer seeds.

We computed scores once per photo on a three-pixel grid anchored to the whole image. The earlier classifier evaluated separate crops, so we measured a fresh control on this common grid. Five alternatives share the same fitted weights, raw scores, grid origin and two smoothing windows.

| Search region | How it was chosen |
|---|---|
| Current | Union of the earlier recurring regions |
| Matched | Locations with the strongest occasional changes, using the exact original area |
| Occasional | Threshold on the 95th percentile of color changes from normal photos |
| Expanded | Union of current and occasional regions |
| Full | Every location |

Each alternative suppresses scores outside its region before and after averaging. We recalibrate each region on the same two held-out sets of healthy images. The matched area is measured in image pixels. Sampling every third pixel can produce a slightly different number of grid points in equally sized regions.

We also tested a local adjustment. Some locations can repeatedly give a strong response in healthy photos. For each network we estimate the root mean square response in a three-cell neighborhood on the two healthy reference sets separately. We divide new scores by one plus the mean of those two estimates. During calibration each set uses the estimate from the opposite set so no image adjusts its own score.

The [peak diagnostic](normal_parts/edge_peak.py) asks three questions about each damaged photo. Does the search region touch the damage? Does the strongest grid point fall inside the annotation? Does its score also exceed both healthy maxima? This exact point comparison is stricter than counting any overlap of a predicted outline. An outline can touch a defect even when its highest-scoring point falls just outside.

### What changed on real defects?

With the stable two-scale rule, the same-area change increased the number of damaged pushpin trays with overlap from zero to 12 / 8. Across all products the count rose from 30 / 23 to 41 / 30, with zero healthy alarms in all four comparisons. These runs make separate decisions for seeds 42 and 7. The result shows a real localization gain for the shared classifier alone. All those defects already had earlier predictions.

The distinction between finding a region and recognizing damage matters. On 81 damaged pushpin trays the original regions touched the defect in 39 photos. The smaller averaging window's strongest point landed inside the damage on zero photos. With the same area selected by occasional changes, the region touched 70 defects, the peak hit 15 / 14 and it cleared both healthy maxima on 12 / 10. The shared classifier still often gives the highest score to a normal detail.

The table below uses agreement between both classifiers. Each must exceed the healthy maxima at both scales on the same photo. The reported outlines use seed 42 / 7 respectively, so their alarm decisions are coupled. The denominators are 432 damaged products and 575 healthy products. No earlier masks are included.

| Region and score | Damaged photos with overlap | Mean structural Dice (%) | Healthy alarms |
|---|---:|---:|---:|
| Current, raw | 26 / 26 | 3.84 / 4.03 | 1 |
| Matched, raw | 34 / 34 | 4.57 / 4.64 | 1 |
| Expanded, raw | 32 / 32 | 4.46 / 4.63 | 1 |
| Current, adjusted | 38 / 38 | 5.50 / 5.36 | 0 |
| Matched, adjusted | 47 / 47 | 6.05 / 5.92 | 2 |
| Expanded, adjusted | 48 / 48 | 6.50 / 6.37 | 0 |
| Full, adjusted | 38 / 38 | 5.24 / 5.63 | 0 |

On the expanded region the local adjustment improved peak placement before any cutoff. For the larger window, the strongest point fell inside 156 / 151 defects, up from 112 / 108. Only 60 / 48 adjusted peaks exceeded both reference maxima at that scale. Both ranking and calibration therefore limit performance.

### Effect on the five-product detector

We selected the expanded, adjusted agreement rule for supplemental inspection after comparing the results above. It localized part of 21 bottles, one box, 13 screw bags, ten pushpin trays and three connectors by itself. Only bottle 073 had an empty incoming prediction in both runs. The new stage covered 480 / 498 of its 567 defective pixels, highlighting 1,179 / 1,305 pixels overall. This gave 54.98 / 53.21% Dice on that photo.

| Five products | Previous | With supplementary check |
|---|---:|---:|
| Damaged photos with overlap | 366 / 367 | 367 / 368 |
| Mean structural Dice per damaged photo (%) | 66.47 / 66.78 | 66.60 / 66.90 |
| Pooled structural Dice (%) | 87.056 / 87.096 | 87.055 / 87.093 |
| Healthy alarms | 0 / 0 | 0 / 0 |

All 15 pooled thresholds passed for both outlines. Logical results were unchanged. The additional background reduced pooled structural Dice slightly. The previous benchmark remains the comparison baseline. This is a retrospective gain in coverage on one photo. It does not show generalization to an unseen product.

The live entry point is `normal_parts.edge_search.learn(roots, seed)`. It fits one classifier pair across all normal collections and returns a function for each collection. Each function accepts an image and a previous mask. The function preserves nonempty masks. For the replay we reused archived counts from earlier stages. We exercised the mask decision on all 1,568 photos per seed using cached neural responses. We used placeholders of the saved areas for nonempty inputs and checked that they were returned unchanged. Recomputing the new bottle prediction directly from the image reproduced its areas and overlaps.

A separate training and collection run for the unadjusted comparison matched all proposal identifiers, pixel counts and decisions. Small floating-point score differences were allowed up to 0.0001. The adjusted and peak comparisons used the same saved-in-memory responses as the first run. The two seed choices for the agreement check do not constitute independent replications.

```bash
python -m normal_parts.edge_search "${roots[@]}" > .artifacts/edge_search_check.json
python -m normal_parts.edge_search_results "${roots[@]}" --verify .artifacts/edge_search_check.json
python -m normal_parts.edge_search --adapt "${roots[@]}"
python -m normal_parts.edge_search_results --adapt "${roots[@]}"
python -m normal_parts.edge_peak "${roots[@]}"
python -m unittest tests.test_edge_search tests.test_shared_edges tests.test_surface_coherence tests.test_change_regions
```

The [recount](normal_parts/edge_search_results.py) reads the tracked [raw](normal_parts_edge_search_results.json) and [adjusted](normal_parts_edge_search_adjusted.json) records. The [peak counts](normal_parts_edge_peak_results.json) list the photo count, eligible count, exact peak hits and hits clearing both maxima for each window.

## What does the network know before its final decision?

A network trained to recognize artificial edits compresses 64 measurements at each location into one answer. A real defect can make an unusual combination of those measurements even when its resemblance to an artificial cut is weak. Breakfast boxes had 40 / 38 correctly placed peaks in the adjusted expanded region at the larger window. Just 1 / 2 cleared both healthy maxima. That gap prompted a test of the representation before the final layer.

The [local feature check](normal_parts/edge_embedding.py) uses the same shared weights across all five products. It learns a separate reference distribution for every 12 by 12 block of grid samples, about 36 by 36 input pixels. Each block uses every fifth healthy training photo, reserved before classifier fitting. The same procedure covers the whole image without a hand-drawn inspection region. Partial blocks repeat the nearest edge. We estimate the mean and covariance of the hidden features and add 1% of the average channel variance to the covariance diagonal. Mahalanobis distance measures how unusual a combination is given the local variation.

We average distances over 3 by 3 and 9 by 9 windows. Each cutoff is the highest window response on healthy validation images. In the table, a hit means the strongest large-window point lies inside the damage. The right column also requires it to clear its large-window cutoff. Pairs use weights 42 / 7. These measurements precede any combination with the existing detector.

| Product | Damaged photos | Peak hits | Peak hits above cutoff |
|---|---:|---:|---:|
| Juice bottle | 94 | 62 / 59 | 21 / 19 |
| Breakfast box | 90 | 56 / 58 | 9 / 9 |
| Screw bag | 82 | 20 / 25 | 2 / 5 |
| Pushpins | 81 | 14 / 17 | 12 / 8 |
| Splicing connectors | 85 | 33 / 37 | 10 / 7 |

The earlier comparison uses a different search area and calibration procedure. The improvement in peak placement precedes calibration, but this experiment cannot isolate the cause of the improvement after thresholding.

### Choosing when to add an outline

We preserve every nonempty earlier prediction. For an empty prediction, we remove a reference distance of eight (the square root of the feature dimension) from the large-window map and keep the connected region around its peak. A narrow outline uses 60% of peak excess and a wide outline uses 30%.

| Rule added to the surface edge baseline | Healthy alarms out of 575 | Damaged photos located out of 432 | Mean structural Dice (%) |
|---|---:|---:|---:|
| Earlier baseline | 0 / 0 | 366 / 367 | 66.47 / 66.78 |
| Both windows, narrow | 15 / 4 | 368 / 369 | 66.73 / 67.00 |
| Both windows, wide | 15 / 4 | 368 / 369 | 66.85 / 67.13 |
| Both windows, wide, 25% extra large-window margin | 1 / 0 | 368 / 369 | 66.85 / 67.13 |
| Require both networks to pass that rule | 0 / 0 | 368 / 369 | 66.85 / 67.13 |
| Also run the earlier adjusted search first | 0 / 0 | 369 / 370 | 66.98 / 67.25 |

We chose the 25% margin after observing healthy pushpin and screw bag errors. The two-network check removed a remaining healthy connector alarm. Both networks must raise an alarm on the same photo. Each draws its own outline. The two columns of results therefore share a decision and cannot establish independent replication. This conservative check alone located only 22 of 432 damaged products in each run.

The two new breakfast box outlines were substantial. On photo 026 the predictions overlapped 1,548 / 1,362 of 2,293 defective pixels, with Dice of 80.42 / 74.22%. On 029 they overlapped 3,470 / 3,149 of 4,310, with Dice of 82.04 / 79.08%. We reran the local reference fit and live prediction on these two images for both models and reproduced the pixel counts. A separate seed 42 prototype fit on the same frozen network yielded the same breakfast box decisions and mask counts, with a maximum distance discrepancy below 0.00014.

### Reproduction

The [recount](normal_parts/edge_embedding_results.py) combines archived earlier counts with the [new measurements](normal_parts_edge_embedding_results.json). The archive includes validation limits, structural peak counts and every candidate above the large-window limit with narrow and wide pixel counts. The experiment reused the shared network weights and computed new hidden features from disk images. The full earlier chain was not retrained. The optional live entry point is `normal_parts.edge_embedding.learn_all(roots, seed)`. It returns one predictor per root accepting an image and a previous mask. The combined figures below use archived predictions for the earlier search.

```bash
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m normal_parts.edge_embedding_results "${roots[@]}"
python -B -m normal_parts.edge_embedding_results --fit "${roots[@]}"
python -B -m unittest tests.test_edge_embedding tests.test_edge_search tests.test_shared_edges tests.test_surface_coherence tests.test_change_regions
```

With both additions pooled structural Dice reached 87.163 / 87.192% and combined Dice reached 91.008 / 90.336%. Logical predictions stayed unchanged. The two added boxes still leave 31 / 30 missed damaged boxes. This is a retrospective result with engineered windows and thresholds. Evaluating a frozen rule on new products remains necessary.
