# Finding narrow splits on recurring items

A cut on breakfast box 052 appeared as separate marks. The [shading confidence study](SHARED_SHADING_CONFIDENCE.md) found that changing the weight of an existing warning could not reliably recover it. In one run the network never proposed a mark touching the damage. We changed what the network saw during training and then checked each decision separately.

**Both runs recovered box 052.** The new inspector changed no other test mask. This is one additional real example, observed twice. All pairs below show seeds 42 and 7.

## How the network learned

The previous inspector groups recurring items by appearance. Only the breakfast boxes produced eligible groups. The [new inspector](normal_parts/shared_surface_shapes.py) reuses those groups and keeps every earlier warning.

We trained the same small convolutional network on 288 item crops from 96 healthy photos. Each training run used 500 batches of ten edits. We compared the earlier broad cuts with uneven depressions, depressions with a bright rim and narrow curved splits. For the splits, a randomly bent line tapers at both ends. The edit varies its width, shading, roughness and blur. The generated mask supplies the training target. No real damage masks enter training or calibration.

The network scores an item in four orientations. After rotating the scores back, we average them. A candidate is a connected group of at least three positive pixels inside the item interior. For each learned item type, we measure the strongest average score on any healthy candidate. We also measure the largest product of score and local texture. Calibration uses all healthy training and validation photos.

1. Keep a single mark when its average score beats the healthy maximum.
2. Also accept two or more distinct marks on the same item if each beats the healthy score-times-texture maximum. A single textured mark caused extra healthy warnings on boxes 044 and 026.
3. For that group, trace connected weaker pixels down to the negative of the healthy maximum average score. This allows nearby shading to contribute to the outline. The expansion can spread too far where the network gives weak scores across a large area.

The shape generator, grouping rule and expansion rule are engineered. We explored score thresholds on box 052 and inspected false alarms during development. The results are retrospective. The final limits depend on healthy examples, and the experiment provides no blind estimate of transfer to new products.

## Results on 275 breakfast boxes

| Check | Physical hits of 90 | Healthy alarms of 102 | Pooled structural Dice | Mean Dice per damaged photo |
|---|---:|---:|---:|---:|
| Previous inspector | 82 / 80 | 1 / 1 | 89.093 / 88.966% | 70.305 / 67.367% |
| Split network, average score alone | 82 / 81 | 1 / 1 | 89.093 / 88.970% | 70.305 / 67.554% |
| One textured mark | 83 / 81 | 2 / 3 | 89.095 / 88.967% | 70.604 / 67.633% |
| Two textured marks | 83 / 81 | 1 / 1 | 89.098 / 88.972% | 70.604 / 67.633% |
| Extended pairs and strong single marks | 83 / 81 | 1 / 1 | 89.110 / 88.983% | 70.991 / 68.020% |

The depression models recovered no additional damaged boxes after healthy calibration. On photo 052 the paired marks covered 188 / 160 of 1,169 defective pixels. Expansion increased that to 596 / 522 while also increasing incorrectly marked pixels from 39 / 8 to 165 / 85. Only 901 damaged pixels fell within the affected item crop. The earlier inspector's logical Dice stayed at 88.813 / 87.362%.

## What happened on simulated damage?

We edited 186 validation items for each exercise. These are fresh edits on backgrounds that also contributed to healthy calibration. This comparison tests each check separately. The deployed sequence keeps previous detections.

| Exercise | Earlier shading check, mean Dice | New split check, mean Dice |
|---|---:|---:|
| Broad cut | 37.301 / 37.933% | 25.255 / 23.096% |
| Depression | 46.515 / 44.792% | 58.922 / 59.176% |
| Depression with rim | 67.462 / 59.908% | 76.685 / 77.110% |
| Narrow split | 48.382 / 44.284% | 67.582 / 72.977% |

Requiring two textured marks alone caught only 0 / 4 of the 186 simulated splits. Most synthetic splits produced a single continuous warning. Keeping the separate strong single-mark check raised this to 159 / 169. The earlier network remains useful for broad cuts.

## Verification

[Seed 42](shared_surface_shapes_42.txt) and [seed 7](shared_surface_shapes_7.txt) show each training recipe. Product rows give recipe, seed, product, check, pooled logical Dice, logical hits, pooled structural Dice, physical hits, pooled combined Dice, healthy alarms and mean structural Dice. Exercise rows give seed, recipe, edit, check, item count, hits and mean Dice. The final row for real photos uses the split recipe and joint check.

The comparison reused saved upstream masks and the previous eligibility checks on the other four products. Both split networks were fitted again from healthy photos and reproduced their original weights. We compared all 550 output masks from the new inspector with the refitted paired check and independently recounted the overlap with the annotations. The single-mark path made no additional changes on real photos. The following commands also regenerate upstream predictions.

```bash
set -eo pipefail
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_surface_shapes_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors} \
    | diff -u "shared_surface_shapes_${seed}.txt" -
done
```
