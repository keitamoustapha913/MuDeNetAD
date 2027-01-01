# Learning which marks are normal for each item group

Both runs of the [previous inspector](SHARED_SURPLUS.md) missed 30 of 90 damaged breakfast boxes. They had 26 misses in common. Several small pits and cuts resembled normal stem openings. The [surface network](SHARED_INJURY.md) compared all items with the strongest response on any healthy validation item. A normal feature in one group could therefore hide an unusual feature in another.

## What changes

The [inventory network](SHARED_BALANCE.md) assigns each crop a role using appearance and the consistency of item counts across intact sets. We accept a split only if both roles occur and their counts stay constant in every healthy training and validation photo. The network receives no fruit names or supplied counts. Here it grouped the 1,053 training crops into sets of 702 and 351. Which role is numbered first can change with the training seed.

Each group gets its own small convolutional network. Both practice the same four synthetic changes to healthy crops for 500 updates. Each learns a separate alert threshold from its highest response on unmodified validation crops. The outline size comes from a second exercise on simulated damage in that group's validation crops. We choose the score drop that gives the best average simulated Dice among ten choices.

The item with the strongest response above its own threshold supplies the outline. We compare raw smoothed peaks before subtracting thresholds to avoid raising an alert on a numerical tie. The new stage only fills empty predictions. This protects existing detections but prevents it from correcting a warning in the wrong place.

## What the controls test

The global control uses the larger of the two validation limits for both networks. The fixed control keeps separate limits. Both use a score drop of four for the outline. The final method also learns this drop separately. These comparisons isolate the effect of calibration within the two specialists. Training two networks also changes the amount of training compared with the earlier single network.

A preliminary comparison applied separate limits to the earlier single network. It flagged five previously unmarked healthy boxes at seed 7. Both shared and separate thresholds can be sensitive to the most extreme examples in a small validation set.

## Results

Pairs show seeds 42 and 7. Both use the same test images.

| Breakfast box method | Damaged photos with overlap out of 90 | Mean structural Dice per photo | Pooled structural Dice |
|---|---:|---:|---:|
| Previous inspector | 60 / 60 | 46.054 / 44.858% | 87.685 / 86.946% |
| Specialists with one limit | 61 / 61 | 47.000 / 45.454% | 87.708 / 86.937% |
| Separate limits and fixed outline setting | 63 / 63 | 48.151 / 47.063% | 87.773 / 86.984% |
| Separate limits and calibrated outlines | 63 / 63 | 48.005 / 47.094% | 87.768 / 86.999% |

Separate limits recovered two more photos per run than the shared limit. The calibrated outlines did slightly worse than the fixed setting in the first run and slightly better in the second. We kept the calibration learned on simulations. The group of 351 training items selected a drop of three and the group of 702 selected four in both runs.

Seed 42 recovered 053, 054 and 067. Seed 7 recovered 047, 050 and 054. Only 054 was recovered by both. Healthy alarms stayed at 2 / 5 of 102 boxes. No logical results changed. Small sample sizes and sensitivity to initialization limit what we can conclude.

Only breakfast boxes qualified for this stage. The [five-product totals](FIVE_PRODUCT_PROGRESS.md) combine freshly measured candidate counts with the earlier inspector's archived predictions. We examined benchmark failures during development. A blind test is still needed. The crop discovery procedure, binary grouping objective and synthetic edits remain design choices.

## Reproduce

Run from the repository root with the five product directories substituted below. The report without arguments reads saved counts. The loop regenerates both archives and independently refits the new stage on all five healthy collections. The optional live runner refits the preceding inspector too.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m normal_parts.shared_specialist_report
for seed in 42 7; do
  python -B -m normal_parts.shared_specialist_report /data/breakfast_box "$seed"
  python -B -m normal_parts.shared_specialist_check "$seed" /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
done
python -B -m normal_parts.shared_specialist_live /data/breakfast_box 42
```
