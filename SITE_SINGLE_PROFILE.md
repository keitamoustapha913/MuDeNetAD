# Did we see two parts or both ends of one part?

On screw bag 082 the two strongest detections in the second run traced the same long screw in opposite directions. The detector marked 2,040 pixels around the screw and overlapped just 47 of the 139,360 annotated pixels. The annotation covers the available area of the bag because a missing screw could have been anywhere inside it.

## Measuring evidence for a second part

The [optional review](normal_parts/site_single_profile.py) reuses the neural component map and the measured segments. The map was trained on healthy photographs using targets derived from isolated contours. No new network is fitted.

We remove the strongest segment from the map, then sum the remaining probability for elongated parts. Separately, we measure the largest textured region left after excluding that segment and the compact objects. We learn the minimum of each measurement over 60 healthy validation bags.

A warning requires two detections of the same segment, allowing the ends to be reversed. Both remaining measurements must fall below their respective healthy minima. We preserve compact inventory alarms. The existing visibility review then estimates where a missing component could fit.

| Measurement | Healthy minimum | Logical bag 082 | Damaged bag 040 |
|---|---:|---:|---:|
| Remaining neural probability, seed 42 | 109.1 | 40 | 122 |
| Remaining neural probability, seed 7 | 100.8 | 33 | 90 |
| Remaining texture in pixels, seed 42 | 1,541 | 123 | 3,201 |
| Remaining texture in pixels, seed 7 | 1,117 | 121 | 3,201 |

The damaged bag also produced two reversed detections. Probability alone would have triggered the check in the second run. Texture supplied evidence for another part. On this set the texture check alone made the same decisions as the two checks together. These observations informed the design. They do not establish that the neural score improves on texture alone.

We also removed the requirement that both detections describe the same segment. Thirteen photos per run then qualified. On logical bag 110 the visibility review returned a 7,250-pixel warning for an 880-pixel defect. The original predictions marked 814 and 816 pixels. We retained the segment check to protect such localized warnings.

## Replay

We used cached detections and fitted networks for all 341 bags at seeds 42 and 7. Seven photos per run met the conditions. All were logical cases. Thirteen of the 14 candidate outlines had the same area and overlap as before. Only bag 082 at seed 7 changed. Its new outline covered 148,637 pixels and overlapped 136,336 annotated pixels. Dice rose from 0.07% to 94.68%. Seed 42 already scored 94.74%.

We repeated the color, coating, edge, faint part, insert, gap, tint and scale reviews on the eight distinct candidate photos. All counts were preserved. We substituted the changed counts into the [loose end replay](SITE_LOOSE_ENDS.md). A fresh five-product run is still needed. All of the gain comes from one large annotation. The number of logical cases with any overlap did not change.

| Measure | Before | With single-part review |
|---|---:|---:|
| Screw bag logical Dice, pooled | 92.210 / 91.315% | 92.210 / 92.291% |
| Mean logical Dice per affected bag | 80.650 / 81.316% | 80.650 / 82.006% |
| Five-product logical Dice, pooled | 91.584 / 91.196% | 91.584 / 91.523% |
| Five-product combined Dice, pooled | 91.161 / 90.721% | 91.161 / 91.016% |
| Mean combined Dice per defective photo | 76.501 / 76.080% | 76.501 / 76.176% |

The approach still assumes an inventory of two elongated objects and uses engineered checks for reversed detections and unexplained texture. Eight and six logical photos remain below 50% Dice. Physical damage localization remains unchanged.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and compare with `--loose-ends`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --single-profile "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```
