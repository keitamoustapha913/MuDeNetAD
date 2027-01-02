# Which damaged parts never get an outline?

The [ranking study](SHARED_SITE_RANK.md) found an overlapping exterior outline on just 38 of 81 damaged pushpin trays, even with free choice among all detected components. We traced the 43 misses through the steps used to draw an outline.

| Candidate stage | Damaged trays with any overlap | Newly excluded |
|---|---:|---:|
| All 81 damaged trays | 81 | — |
| Recurring exterior region around any detected component | 49 | 32 |
| Expected brightness above half the component peak | 47 | 2 |
| Remove pixels near observed brightness | 38 | 9 |

Both runs gave the same counts. These stages include the same one-pixel expansion before mapping back to the photo. The first loss includes defects on parts that were never detected. The 32 misses cannot all be attributed to the exterior region's width.

## Learning the body shape

A pin with a piece missing from its colored body can still have an intact metal extension. To examine that failure, we added a [body reconstruction network](normal_parts/shared_site_body.py) to the [exterior predictor](SHARED_SITE_COMPLETION.md). The same count qualification ran on all five categories. Only pushpins qualified.

1. Use 1,440 aligned components from 96 healthy training photos and include both orientations. Resize each colored silhouette to 52 by 52.
2. Remove up to 60% of the projected span along a random direction. Set the cut fraction to zero for a quarter of the batch. Train a network with a 16-number representation to reconstruct the original silhouette. The target is the unedited healthy part.
3. Compare the observed silhouette with the reconstruction. A control uses the mean healthy silhouette instead. Rank components by the sum of squared differences and highlight pixels where the resized absolute difference exceeds 0.5.
4. Require the strongest score to exceed all scores on 69 healthy validation trays. Keep the highest scoring component per method. Combine body and exterior masks by taking their union.

The experiment still uses engineered alignment, synthetic cuts and thresholds. At inference a broken part can change the alignment itself. Training cuts are applied after alignment, so the model does not see that effect during training.

## Candidate coverage before selection

Neural body outlines overlapped real damage on 27 / 28 trays across seeds 42 and 7. Of those, 14 / 15 had no overlapping exterior outline. Together the candidate families covered 52 / 53 of 81 trays. Mean silhouettes reached 53 in both runs when combined with the exterior candidates.

With perfect selection of one candidate per photo, the maximum mean Dice rose from 19.570 / 19.635% for exterior alone to 23.568 / 23.673% with neural body candidates. Mean silhouettes gave 23.117 / 23.160%. These bounds use annotations only for retrospective analysis. They do not measure detector performance.

## What the calibrated detectors found

Pairs show seeds 42 and 7. A hit requires one correctly highlighted pixel. Pooled structural Dice includes false positives on healthy trays. Mean Dice gives each damaged tray equal weight.

| Detector | Structural Dice | Mean Dice per damaged tray | Hits of 81 | Healthy alarms of 138 |
|---|---:|---:|---:|---:|
| Exterior | 1.661 / 2.017% | 1.970 / 2.246% | 3 / 4 | 0 / 0 |
| Mean body | 10.718 / 10.718% | 4.073 / 4.073% | 19 / 19 | 0 / 0 |
| Reconstructed body | 12.729 / 12.768% | 5.666 / 5.632% | 22 / 23 | 4 / 2 |
| Exterior and mean body | 11.794 / 12.016% | 5.923 / 6.084% | 21 / 21 | 0 / 0 |
| Exterior and reconstructed body | 13.735 / 13.979% | 7.503 / 7.603% | 24 / 25 | 4 / 2 |

The additional body check accounts for most of the improvement. Compared with a simple average body, reconstruction recovered three and four more damaged trays by hit count but also triggered four and two more alarms on healthy trays. The low per-photo scores show that many outlines cover only a small fraction of a defect.

## Combining with learned positions

The [position model](SHARED_SITE_BACKGROUND.md) already finds many logical defects. We retrained its full background-preserving version and added the calibrated exterior and body predictions. Fill uses them only on photos where the position model is silent. Add takes the union on every photo. No method receives the defect type at inference.

| Method | Logical Dice | Structural Dice | Combined Dice | Mean structural Dice | Structural hits | Healthy alarms |
|---|---:|---:|---:|---:|---:|---:|
| Position model | 85.200 / 85.041% | 25.479 / 24.197% | 84.534 / 84.332% | 7.541 / 8.022% | 14 / 16 | 0 / 1 |
| Mean fill | 85.200 / 85.041% | 25.934 / 24.424% | 84.488 / 84.291% | 10.808 / 10.298% | 28 / 27 | 0 / 1 |
| Neural fill | 85.193 / 85.037% | 26.547 / 24.866% | 84.488 / 84.292% | 11.774 / 11.004% | 28 / 27 | 4 / 3 |
| Mean add | 85.175 / 85.015% | 25.632 / 24.506% | 84.429 / 84.226% | 10.980 / 10.671% | 31 / 30 | 0 / 1 |
| Neural add | 85.171 / 85.013% | 26.308 / 25.052% | 84.431 / 84.226% | 11.938 / 11.376% | 31 / 30 | 4 / 3 |

All five approaches reached 78 of 91 logical defects in each run. Both add variants reached the same number of damaged trays. Reconstruction improved mean structural Dice over the average shape but cost additional healthy alarms. Combined Dice fell slightly. The structural target is still far away for this experiment. The shared inspector remains unchanged. These comparisons reuse a development benchmark and establish no transfer to new products.

## Reproduction

Two [reports](shared_site_body_results.txt) matched byte for byte. The exterior and position scores also matched the earlier archives.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.shared_site_body_report \
  /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
```

Qualification, coverage and score rows follow the [exterior report format](SHARED_SITE_COMPLETION.md#reproduction). Bound rows give photos with any overlapping candidate, additional overlaps beyond the old exterior candidates, maximum mean Dice selecting one candidate per photo and the corresponding maximum when the old exterior candidates are also available. Raw means before calibration. Union combines body and exterior. Site is the earlier position model.
