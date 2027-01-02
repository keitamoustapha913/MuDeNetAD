# Learning how far a connection extends

The [interior split model](SHARED_PART_SPLIT.md) still missed 41 / 40 damaged connectors. In several photos a wire approached the right part but stopped short or extended alongside it. The [path check](SHARED_LINK_TRACE.md) inspected the middle of the connection and could overlook a loose end.

## How we estimate the tip

We repeat the healthy pair search on all five collections. Only connectors qualify. Each run uses 96 healthy training photos and 60 healthy validation photos. No product name or fixed attachment coordinates enter the new check.

1. Estimate the median color along the central path. Match nearby pixels by scaling that color to the brightness at each pixel. This helps track material through shadows.
2. Follow the connected region nearest each end. A housing can resemble a thick extension of the wire. Measure where the narrow portion starts after the last broad cross section. Distances are relative to the discovered part center and use the previously learned repeat interval for scale.
3. Predict the healthy start distance using the training median, the opposite end or a small neural network. The network receives path color, part width, depth, absolute sideways offset and the opposite start. A control network learns from randomly reassigned distances. For each method, use the largest absolute prediction error on the healthy training and validation photos as the alarm limit.
4. Choose the tip farthest from the training median. If it exceeds the error limit, draw the area between the expected and observed starts. The opposite attachment helps estimate the expected lateral position. For a wire extending past the expected contact, we also test following its visible path.
5. Learn where a connection affects the interior of a part. Compare the appearance of an occupied site with the other sites on the same part across healthy training photos. Keep the largest connected region above 65% of the median difference map's peak on the housing side. We use its extent to mark the expected contact and compare against leaving that area out.

All checks keep prior warnings. The sampling distances, color tolerance, width test and outline rules are engineered. Test misses informed the design, including the comparison of alternative outlines. The main inspector is unchanged.

## Prediction on healthy validation images

Mean absolute error in half-resolution pixels for seeds 42 and 7 was 1.892 / 1.892 for the training median, 1.817 / 1.817 for the opposite end, 2.086 / 1.747 for shuffled training and 1.425 / 1.396 for the neural prediction. The neural network had the smallest average error. Its maximum healthy errors varied between 8.644 and 5.668 pixels, affecting which test cases triggered a warning.

## Results on real defects

Each pair shows seeds 42 and 7 on the same connector photos. A hit means at least one pixel overlaps the annotated damage.

| Check | Structural Dice | Mean structural Dice per damaged photo | Hits of 85 | Healthy alarms of 119 |
|---|---:|---:|---:|---:|
| Previous | 81.948 / 79.898% | 39.157 / 38.301% | 44 / 45 | 0 / 2 |
| Median start | 81.402 / 79.399% | 42.542 / 41.686% | 51 / 52 | 1 / 3 |
| Opposite start | 81.588 / 79.580% | 42.542 / 41.686% | 51 / 52 | 0 / 2 |
| Shuffled targets | 81.615 / 79.276% | 41.957 / 41.101% | 50 / 51 | 0 / 4 |
| Neural prediction | 81.606 / 79.256% | 42.569 / 41.713% | 51 / 52 | 0 / 4 |
| Opposite start and tracing, without contact area | 82.461 / 80.439% | 43.072 / 42.216% | 51 / 52 | 0 / 2 |
| Opposite start and tracing, with contact area | 82.381 / 80.374% | 43.651 / 42.794% | 51 / 52 | 0 / 2 |

Tracing visible material improved both pooled and per-photo Dice. Including the predicted contact area gave a small advantage in per-photo overlap and a small loss in pooled Dice. We retain both variants. The version with the contact area recovered seven misses per seed without new healthy alarms. Logical Dice stayed at 91.391 / 91.402% with 106 of 108 hits. Combined Dice reached 90.922 / 90.849%.

The improvement came from comparing ends and tracing the wire. The neural distance predictor added two healthy alarms in the second run. Both traced variants missed 34 / 33 physical defects and fell short of 85% structural Dice. This retrospective comparison still needs blind evaluation.

## Reproduction

The [saved report](shared_link_tips_results.txt) follows the [earlier conventions](SHARED_PART_SPLIT.md#reproduction). Tip rows show training and validation photo counts, validation error, maximum healthy error and the number of pixels retained in the contact template. Changed rows compare with the combined split check. Only connectors qualified. The other four products retain their earlier scores.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B -m normal_parts.shared_link_tips_report \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_link_tips_results.txt -
```
