# Can normal images reveal a missing section of packaging?

After the [direction review](SITE_DIRECTION_REVIEW.md), two damaged breakfast boxes had empty predictions where part of the bright rim was missing. A dark background becomes visible there. We tested the same procedure on all five collections without supplying a rim location or product name.

## Finding and outlining a gap

The [surface check](normal_parts/site_missing_surface.py) learns the darkest grayscale value and highest local contrast at each position in healthy training images. A three-pixel neighborhood allows small shifts. Contrast is the absolute difference from a 15 by 15 local average. We average positive excesses over nine by nine pixels and divide each channel by its maximum on healthy validation images, floored at one. The peak product must exceed one. One channel can compensate for the other. We only review empty predictions.

The reference is the median grayscale image from every tenth healthy training example. A convolutional network sees brightness, the reference, the drop in brightness and local contrast. Training uses 384 random patches with artificial dark ellipses and 500 optimizer steps. Labels mark drops above 60 gray levels before blurring the edit. The direct control thresholds the drop from the median at 60. Each outline retains only the connected region containing the peak.

## Breakfast box results

Pairs show seeds 42 and 7. Both methods recovered exactly the same two photographs. Neither changed any healthy prediction or any result on another product.

| Method | Structural Dice pooled (%) | Mean structural Dice (%) | Complete misses of 90 |
|---|---:|---:|---:|
| Incoming | 86.221 / 85.255 | 46.368 / 45.006 | 26 / 27 |
| Direct | 86.275 / 85.309 | 48.334 / 46.973 | 24 / 25 |
| Neural | 86.275 / 85.310 | 48.331 / 47.009 | 24 / 25 |

The location check accounts for the two recoveries. There is no consistent advantage to neural outlines here.

## Does the outline transfer?

For an exploratory control we kept the same peaks and box reference. We replaced the local training data with 96 synthetic examples each from juice bottles, screw bags, connectors and pushpins in that order. Each call to `synthetic` used the same run seed and the source collection's own median. We passed the four arrays together to `convfit` and applied `outline` to the two candidate images.

| Structural photo | Direct Dice (%) | Local neural Dice (%) | Transferred neural Dice (%) |
|---|---:|---:|---:|
| 001 | 85.13 | 85.30 / 88.39 | 58.02 / 38.19 |
| 002 | 91.84 | 91.33 / 91.86 | 74.59 / 85.38 |

On 001 the transferred network covered only 161 and 93 of 394 annotated pixels. Two familiar examples cannot establish generalization. The candidate rule assumes spatial stability and dark damage. Benchmark failures influenced the design.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run the local model and direct control together.

```bash
python -m normal_parts.site_set_route "${roots[@]}" --missing-surface
python -m unittest discover -s tests -p test_site_missing_surface.py
```

We reused incoming predictions, reloaded normal images, rescored empty predictions and checked class order, annotated area and overlap bounds for all 1,568 photographs at both seeds. All 15 pooled targets passed in both runs. The separate transfer control above was run interactively.
