# Reconstructing missing sections of packaging

The standalone detector missed the chip in breakfast box 001 and highlighted too much of box 002. An [earlier experiment](SITE_SILHOUETTE.md) already found both by training on synthetic cuts. Here we learn to reconstruct a healthy outline by hiding sections of it. No cut shapes or product coordinates are supplied.

## What the network learns

On each of the four sides, measure the distance to the first bright pixel along each row or column. Estimate the brightness cutoff from healthy training photos with Otsu's method. Combine all four profiles, center and scale each measurement, and hide random blocks on each training step. A network with a 16-value bottleneck predicts the complete normal profile.

Many measurements are unreliable. On some products a line can pass through an opening or reach a different component from photo to photo. Early versions flagged healthy photos across several categories. We now score positions where the median edge lies inside the frame, healthy reconstruction error averages at most one pixel in root mean square and the largest absolute error is at most three pixels. Boxes and pushpin trays qualified. The same procedure found no eligible positions on bottles, bags or connectors.

We average errors along each side separately. The strongest inward displacement must exceed the healthy maximum by one pixel. We trace the gap between the predicted and observed edges and check that its brightness resembles the background. A correction can fill an empty prediction or shrink a larger one that covers most of the proposed gap. These checks and the profile representation are engineered. Test errors informed the design.

## Does context help?

We hid a contiguous stretch of each healthy validation outline and measured mean absolute prediction error in pixels. The sampling seed was 17. We drew stretches where training variation was at most four pixels and the typical edge was inside the frame. The validation images also contributed to alarm calibration.

| Product | Photos | Median outline | Network, seed 42 | Network, seed 7 |
|---|---:|---:|---:|---:|
| Breakfast box | 62 | 0.931 | 0.830 | 0.813 |
| Pushpins | 69 | 2.052 | 0.727 | 0.839 |

For real photos the median comparison uses the same eligibility mask learned from reconstruction errors. It isolates the choice of expected edge position.

| Box | Previous Dice (%) | Median outline (%) | Network (%) |
|---|---:|---:|---:|
| 001 | 0 / 0 | 78.02 / 78.02 | 86.46 / 87.43 |
| 002 | 67.05 / 61.65 | 92.09 / 92.09 | 92.26 / 92.21 |

The network found 300 and 306 of the 394 annotated pixels on 001 with no extra pixels. On 002 the number of extra pixels fell from 1,119 and 1,514 to 22 and 15. The tighter masks also lost 117 and 163 correct pixels. The archived synthetic-cut detector scored higher on 001. These results establish an improvement over the preceding standalone stage on two photos. They do not establish superiority over all earlier configurations.

## Scope and reproduction

We fit the new stage on healthy photos for each of the five products in both seeds. We screened all photos in the two eligible categories and reconstructed the earlier mask for any nonempty prediction that could change. We checked those masks against their recorded area and overlap counts. The replay retained earlier counts elsewhere. Only the two boxes changed. Mean structural Dice per damaged box rose from 53.01% and 50.65% to 54.25% and 51.96% in the respective runs.

Compare `cast_selected`, `recess_median` and `recess_learned` in the full pipeline. For the hidden-section experiment call `reconstruction_check(recess_check, val, seed=17).mean(0)` on each eligible fitted model in `normal_parts.site_recess`.

```sh
python -m unittest tests.test_site_recess
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --recess
```

## Choosing how much to trust a reconstructed edge

The original check discards a position when healthy reconstruction errors cross either fixed limit. This can exclude an otherwise useful edge after one bad measurement. We compared it with a continuous weight computed from each position's healthy errors. The weight is the exponential of the negative mean squared error in pixels. Both methods use the same neural reconstruction, frame exclusions, one-pixel alarm margin and outline rules. The exponential function is an engineering choice.

For each healthy validation photo we simulated a curved notch in a randomly chosen stretch of the exterior and replaced the affected bright pixels with the median background color. The simulated depth ranged from 3 to 15 pixels. We scored the entire resulting mask against the pixels changed. The selector keeps whichever method gives higher mean validation Dice. Ties and collections without eligible stretches keep the earlier rule.

| Validation set | Fixed limits, Dice (%) | Continuous weights, Dice (%) | Selected in both runs |
|---|---:|---:|---|
| 62 breakfast boxes | 59.10 / 58.83 | 45.80 / 58.12 | Fixed limits |
| 69 pushpin trays | 16.92 / 10.14 | 18.09 / 11.34 | Continuous weights |

We repeated the simulation with a different sampling seed on the healthy test photos. Scores below measure the edge check alone, starting with an empty prediction.

| Test set | Fixed limits, Dice (%) | Continuous weights, Dice (%) | Fixed limits, any overlap | Continuous weights, any overlap |
|---|---:|---:|---:|---:|
| 102 breakfast boxes | 66.51 / 68.79 | 55.24 / 65.03 | 71 / 73 | 58 / 69 |
| 138 pushpin trays | 15.54 / 11.45 | 17.77 / 14.68 | 69 / 67 | 88 / 84 |

The weighted check found more simulated tray cuts, but outlines remained poor. The box results explain why we retained the earlier option. We also tried perturbing the numerical profiles directly. That test omitted foreground extraction and the final background check, so it was less informative about localization. The healthy test diagnostics informed the design of the selector and are retrospective.

For each seed we scored all five products with the new stage using the previous replay as input. The selected, weighted and fixed versions produced identical per-photo pixel counts on the real benchmark. Only boxes 001 and 002 triggered replacements or additions, as before. There is no measured improvement on real defects from this change.

Run the same `--recess` command above and compare `recess_learned`, `recess_weighted` and `recess_selected`. To reproduce the synthetic comparison with a fitted `recess_check`, healthy validation images `val` and a collection path `root`, use the following code.

```python
from normal_parts.data import read
from normal_parts.site_recess import image_check

healthy = [read(path) for path in sorted(root.glob("test/good/*.png"))]
for images, seed in [(val, 17), (healthy, 23)]:
    result = image_check(recess_check, images, seed)
    if len(result):
        print(len(result), result.mean(0), (result > 0).sum(0))
```

## Fresh five-product verification

A fresh run from the source photographs at commit `3c205d3` reproduced the archived `recess_selected` pixel counts on all 1,568 photographs for both training seeds. Each record contains the annotated area, intersection and predicted area. Comparing these counts does not verify identical mask shapes. The run predates the subsequent strip, color and surface experiments.

We compared SHA-256 digests of `json.dumps(records[seed, "recess_selected"], sort_keys=True).encode()` from the replay and the fresh fit.

| Seed | Matching digest |
|---|---|
| 42 | `8030f010d64ade04ec9f6d70671997b4247fae06b1de86deb0d8919b718f2b0a` |
| 7 | `69226b276c611bbb3af6480b4cdf5ef9e0ecff8be76e71c7c5a98ecda19dda94` |
