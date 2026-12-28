# Finding a narrow reflection between objects

Three large missed regions on breakfast boxes appeared in gaps between fruit. Their colors resembled healthy packaging. In photo 022 a long, bright reflection stood out against the material on both sides. Looking for a bright pixel alone also picked up normal highlights.

## Experiment

Use the repeated-object region and scale from [the split detector](SITE_SPLIT.md). Only breakfast boxes qualified in the earlier five-product run. Detect straight segments longer than 20 pixels with midpoints in that region. Sample 32 cross sections along each segment. For each, compare the brightest central pixel to the brighter of the two surrounding strips. Keep the tenth percentile of those differences to favor sustained reflections.

We compared two scores on the same candidates.

- `glint_product` multiplies length by positive contrast.
- `glint_learned` trains a small neural network to distinguish healthy measurements from synthetic examples with increased length and contrast. Each increase ranges from zero to four training standard deviations.

The initial neural score calibrated on 62 healthy validation photos also flagged healthy photo 045 in seed 42. The final limit uses the maximum over those photos and all 351 healthy training photos. This removed that alarm. The limit changed from 3.51 to 3.71 in seed 42. Photo 022 scored 10.19.

Where the earlier mask is empty, draw a band around the strongest qualifying segment. Its width comes from the earlier estimate of object scale. Keep pixels in the discovered region whose darkest channel exceeds an Otsu threshold learned on healthy images. Here the width was 64 pixels and the threshold was 104.

## Results

The replay evaluated the 116 and 122 previously empty box predictions in seeds 42 and 7. We retained earlier counts elsewhere. Both methods recovered only 022. They marked 5,575 pixels, including 5,381 of 8,878 annotated pixels, for **74.46% Dice**. All healthy and logical predictions stayed unchanged after calibration.

| Breakfast box metric | Previous, seeds 42 / 7 | Updated, seeds 42 / 7 |
|---|---:|---:|
| Pooled structural Dice (%) | 86.52 / 86.24 | 86.71 / 86.44 |
| Mean structural Dice per damaged photo (%) | 52.01 / 49.66 | 52.83 / 50.49 |
| Complete misses out of 90 damaged photos | 21 / 26 | 20 / 25 |

The same case improved in both runs. The simpler score matched the neural score on all per-photo counts. There is no evidence here of a benefit specific to the neural classifier. Cases 006 and 015 remain missed. The segment measurements, synthetic changes and outline rule are engineered. Test inspection informed the design and calibration choice. Independent evaluation is still needed.

## Reproduction

The full command refits the preceding stages as well. Compare `contact_learned`, `glint_product` and `glint_learned`.

```sh
python -m unittest tests.test_site_glint
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --glint
```
