# Inspecting the material near uncertain endpoints

Two screw bags had conflicting length estimates after the [insertion experiment](SITE_INSERT_BOUNDARY.md). Both leading parts in 045 appeared short because the surface of one became faint. In 014 a tear lay near the longer part and one length estimate ran beyond the normal range.

## Checking for a faint extension

When a local warning accompanies two short estimates, the [endpoint review](normal_parts/site_tip_context.py) projects both parts into the interval between the two learned lengths. We measure the strength of the learned repetition frequency relative to other frequencies along each line. If the surface continues, the repetition can remain visible where the brightness has faded.

The reference comes from healthy validation views grouped by their estimated length. We require a score above the maximum short response and at least halfway from that maximum to the median long response. An earlier midpoint between the two medians let nearby objects alter logical warnings. We draw the extension only on the part with the stronger response and use the spread of supported lines to estimate its width.

## Looking for a nearby tear

For an empty prediction, we check whether both estimated lengths reach the long range and at least one extends beyond it. Independent contour matches must still find both normal lengths. We exclude the known compact parts and the central material of each elongated part. In the surrounding region we measure local changes in brightness, downweighting edges that point consistently in one direction. The peak must exceed the highest response in qualifying healthy validation photos.

We compare the connected rough patch with a wider outline linking three observations. These are the peak response, the nearby darkest patch and a point just beyond the nearest endpoint toward the dark patch. The wider outline fills the convex hull of small neighborhoods around these points. The resulting shape is an engineered approximation. The more precise 3 by 3 brightness average replaced an earlier 5 by 5 average after inspection of the development result.

## Results

Pairs show seeds 42 and 7. Mean structural Dice gives equal weight to all 82 damaged bags.

| Method | Pooled structural Dice (%) | Mean structural Dice (%) | Complete misses |
|---|---:|---:|---:|
| Incoming | 84.165 / 84.187 | 77.230 / 77.154 | 2 / 2 |
| Periodic extension | 84.610 / 84.638 | 77.695 / 77.611 | 2 / 2 |
| Also mark the rough patch | 84.665 / 84.693 | 78.107 / 78.023 | 1 / 1 |
| Use the wider tear outline | 84.905 / 84.935 | 78.663 / 78.578 | 1 / 1 |

Dice rose from zero to 79.4% on 014 and from 51.7% and 52.6% to 89.9% and 90.0% on 045. All other rows stayed unchanged. The remaining complete miss is 036 with 32 annotated pixels. Both pooled results still fall short of the strict 85% target.

## Reproduction and limits

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
python -m normal_parts.site_set_route "${roots[@]}" --tip-context
```

The comparison reused the fitted upstream models and predictions and recomputed calibration for both seeds. We checked labels and annotated areas against independent references for all four methods across 1,568 photos per seed. Only screw bags supplied the required models. The two seeds share the same photos. Each correction depends on a single development example and uses hand-designed rules informed by benchmark errors. Generalization remains unverified.
