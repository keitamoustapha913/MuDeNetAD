# Learning how far damage extends around a recurring detail

The [missing print check](SITE_GLYPH.md) recovered erased characters but saw just 60 of 1,544 damaged pixels on bottle 082 in the second run. The damaged area continued outside the printed text. We tested whether aligning nearby material to the same reference would recover more of it.

## What the system learns

1. Search for stable fine detail using the same procedure in each collection. Bottles, boxes and bags supplied a reference. Pins and connectors did not.
2. Align the surrounding 20 pixels on each side. Estimate the first and 99th percentiles of each color channel at each location in healthy training images. Allow a one-pixel shift.
3. Learn where large deviations are routine. Subtract the local maximum smoothed training error with two pixels of tolerance. Measure the strongest remaining response on healthy validation images.
4. Trigger a review when a response outside the central reference exceeds twice the validation limit. Only connected areas with evidence outside the center are eligible. Keep the larger of the proposed and earlier masks by pixel count. This last rule can replace a better outline with a worse one.

A shared seven-input neural classifier sees the deviation, local uncertainty, nearby maximum and four neighborhood averages. Training blends random colored ellipses into healthy patches. The baseline samples every tenth pixel outside each ellipse as background. The boundary experiment also includes every pixel in a four-pixel band just outside the original ellipse. Both versions use the same simulated defects.

The fixed comparison closes gaps in the color residual and grows the outline by one pixel. The loose comparison uses the validation maximum without doubling it. The transfer control excludes the evaluated collection from neural training and retains its healthy reference and calibration.

## Reproduction

Use the extracted roots in this order. The first command fits the new stage again and checks the archived pixel counts. The second uses archived earlier predictions and verifies annotation areas and single-photo sensitivity.

```bash
roots=(juice_bottle breakfast_box screw_bag pushpins splicing_connectors)
python -m normal_parts.site_fringe_check "${roots[@]}"
python -m normal_parts.site_fringe_results "${roots[@]}"
```

## Results on damaged bottles

| Mean Dice per damaged photo | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous warnings | 76.40% | 73.39% |
| Neural classifier with uniform background sampling | 77.35% | 77.77% |
| Neural classifier with extra boundary examples | 78.17% | 78.66% |
| Boundary classifier trained on other collections, network seed 42 | 78.07% | 78.47% |
| Fixed color comparison | 78.33% | 78.73% |

The experimental neural pipeline uses extra boundary examples. This reduced the predicted area on photo 070 from 400 to 232 pixels in seed 42 while retaining all 144 marked pixels. On photo 082 the second run now covers 972 of 1,544 damaged pixels. Photo 018 remains difficult, with only 408 and 401 of 1,955 marked pixels recovered. The fixed method still narrowly leads on average.

Complete physical misses across the five products fell from 38 to 37 and from 37 to 32. Only damaged bottle predictions changed. The loose comparison increased healthy alarms from 9 to 13 and dropped screw-bag structural Dice below 85%. The stricter gate kept healthy alarms at 9 of 575.

These are retrospective development comparisons. The margin width, confidence multiplier and replacement rule remain manual choices. The two starts share simulated examples and earlier fitted stages. A repeated fit reproduced all saved counts for this stage. Neither transfer nor repetition demonstrates performance on an unseen product.
