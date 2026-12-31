# Why turning a photograph changed the surface warning

The [hidden-center predictor](MARK_PREDICTION.md) recovered a split orange in breakfast structural photo 052. After turning the training, validation and test images a quarter turn and fitting again, only one of two seeds still found the tear. We investigated the inputs to the predictor before changing the network.

## Where the difference enters

The material discovered on the turned training photos had 99.31% intersection over union with its original region after undoing the turn. We then compared the 24 candidate patches in rank order on photo 052 and every 24th healthy training photo. Of 384 positions, 314 still pointed to the same pixel. Of those, 143 patches matched more closely when reversed end to end. A local axis can point in either of two directions. An asymmetric patch predictor can give different answers in the two directions.

Changing only the test images revealed a larger problem. After a half turn, a previously fitted model still searched the original material coordinates. It raised alarms on 91 / 71 of 102 healthy test photos at seeds 42 / 7. Both predictions on 052 missed the actual damage entirely. These numbers measure the surface recovery check by itself.

## A reference learned from healthy photographs

The new step chooses one orientation for the training set. It places the long dimension horizontally and breaks the remaining ambiguity by comparing the summed brightness of the left halves of the mean color thumbnails. For square photographs all four directions compete. Thumbnail values break brightness ties. This convention is engineered. It requires no product name or component coordinates.

The system stores the mean thumbnail as a reference. It chooses the orientation of each validation or inspection photo that best matches that reference by squared color difference. All image turns are lossless index rearrangements. Only the comparison thumbnails are resized. The detector returns the predicted mask to the input orientation. Earlier warnings pass through unchanged.

## Independent retraining

We retrained after turning all the breakfast photos 90 degrees counterclockwise, then reversed the predicted masks for scoring. Each pair lists seeds 42 and 7.

| Isolated test | Before alignment | With alignment |
|---|---:|---:|
| Dice on structural 052 | 36.50% / 0% | 52.18% / 52.18% |
| Correct pixels on 052 | 472 / 0 | 592 / 592 |
| Healthy alarms | 0 / 0 | 0 / 0 |

The aligned refits reproduced both original validation limits and all proposed pixel counts on 275 breakfast test photos. Counts alone cannot prove spatial equality. We also tested a fixed model with rotated inputs and compared the restored masks pixel by pixel.

## Testing individual photos in new orientations

Turning just the test photo by 180 degrees moved the unaligned warning on 052 completely away from the damage at both seeds. The aligned masks on this image were pixel-identical after reversal at 0, 90, 180 and 270 degrees. There were no alarms on the 102 healthy breakfast photos in any of those orientations at either seed.

For each seed we also compared all 275 aligned breakfast test masks with the corresponding original unaligned baseline masks in the original frame. Across 2,200 comparisons including all four orientations, zero pixels changed. The isolated step produced eight warnings at seed 42 and five at seed 7 in every orientation. These counts include proposals that earlier predictions suppress.

Across five collections we also verified the input to this step. The training references and normalized training pixels were identical when each entire training batch was rotated by any quarter turn. For each validation and test photo we compared the three rotated views with its aligned original. All three yielded the same aligned pixels.

| Product | Training | Validation | Test | Test photos aligned differently from batch | Mismatched rotated inputs |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 335 | 54 | 330 | 0 | 0 |
| Breakfast box | 351 | 62 | 275 | 0 | 0 |
| Screw bag | 360 | 60 | 341 | 2 | 0 |
| Pushpins | 372 | 69 | 310 | 0 | 0 |
| Splicing connectors | 360 | 60 | 312 | 4 | 0 |

An orientation choice that differs from the training batch can be caused by an unusual appearance. No ground truth for camera direction was used. Only breakfast boxes qualified for this recovery step. On the original images fresh fits matched every [saved proposal](normal_parts_mark_prediction_results.json) and threshold for both seeds across all five collections. The other four collections still skipped the step.

## Scope

This correction is confined to the final surface recovery step. It assumes a consistently oriented training batch. Its reference can be ambiguous for symmetric products. Quarter turns do not test arbitrary angles, new cameras or unseen products. The development benchmark motivated this correction.

## Reproduction

Use the ordered roots and environment in [the setup notes](LIVE_INVENTORY.md). The first command checks training and alignment inputs for every product. The second checks ordinary predictions. The remaining commands isolate the turned breakfast photos.

```bash
python -m normal_parts.mark_frame_check "${roots[@]}"
python -m normal_parts.mark_prediction_check "${roots[@]}"
python -m normal_parts.mark_prediction_check --rotate --without-alignment "${roots[1]}"
python -m normal_parts.mark_prediction_check --rotate "${roots[1]}"
python -m normal_parts.mark_prediction_check --test-turns 2 --without-alignment "${roots[1]}"
python -m normal_parts.mark_prediction_check --compare-masks "${roots[1]}"
```
