# Does removing camera changes help locate wrong components?

The [shared relationship scorer](SITE_AGREEMENT.md) recognized simulated swaps on healthy photos. It still missed more real logical defect pixels than a simple visual distance score. We tested two possible causes independently.

## Camera motion and brightness

A camera shift moves many cells together. A change in lighting can also affect much of an image. If the scorer learns these clues, swapping a cell between two healthy photos can be easy for the wrong reason.

We estimate a template from 32 healthy training photos per product. At a reduced resolution we repeatedly align the photos by normalized correlation and take their median. We translate a new photo to match the template. An optional second step subtracts the median brightness difference from the cell colors. Neither step uses the defect mask. During evaluation we shift the annotations by the same amount, with zero padding, and count any cropped defect pixels as missed.

To test the correction itself, we moved each of 305 healthy validation photos 12 pixels right and 8 up and added 10 brightness levels, clipping at 255. We measured the mean absolute change in the color and texture features. Smaller values mean greater stability.

## Training for localization

A patch can be more suspicious than its original version yet still rank below many ordinary patches elsewhere. We changed how the network learns from simulated misplacements. In each healthy photo we average the scores of the 26 highest-scoring original cells. A displaced patch learns to score above that average. For same-position swaps we keep the comparison against the original patch. The network architecture and reference inputs stay the same. Training now samples two whole photos per step instead of 512 independently selected cells. This changes batch composition along with the loss.

Both experiments rotate the product left out of neural training. Each product provides its own reference images. As before, we select 26 of 256 cells and measure the percentage of marked logical defect pixels covered, averaging over individual photos. This metric is recall at a fixed area, not Dice. The alignment experiment retains the original training objective. The loss experiment uses unaligned photos.

## Reproduction

Set the roots array in order to juice_bottle, breakfast_box, screw_bag, pushpins and splicing_connectors.

```bash
python -m normal_parts.site_fixture_check "${roots[@]}"
python -m normal_parts.site_agreement_check "${roots[@]}" --spatial
python -m unittest tests.test_site_fixture tests.test_site_agreement
```

The first command reports unmodified, aligned and brightness-corrected views in that order. Each real row contains visual distance followed by network seeds 42 and 7. The second command appends the two new training runs to the earlier comparison.

## Results

| Healthy feature change | Original | Aligned | Aligned and brightness corrected |
|---|---:|---:|---:|
| Juice bottle | 10.36 | 5.41 | 0.98 |
| Breakfast box | 16.51 | 5.44 | 0.85 |
| Screw bag | 8.90 | 6.45 | 2.56 |
| Pushpins | 11.26 | 6.54 | 2.15 |
| Splicing connectors | 9.60 | 6.84 | 3.09 |
| All 305 photos | 11.38 | 6.16 | 1.94 |

The correction made the healthy measurements much more stable under the injected changes. The benefit did not reliably carry over to real localization. The table shows recall percentages for seeds 42 and 7.

| Product | Original mixed training | Aligned | Aligned and brightness corrected | Whole-photo loss |
|---|---:|---:|---:|---:|
| Juice bottle | 52.99 / 52.93 | 53.13 / 53.13 | 54.23 / 52.38 | 55.79 / 54.78 |
| Breakfast box | 26.37 / 27.49 | 27.73 / 27.60 | 27.08 / 27.51 | 27.97 / 27.54 |
| Screw bag | 21.07 / 19.95 | 18.56 / 18.75 | 20.68 / 19.86 | 16.00 / 16.32 |
| Pushpins | 34.68 / 33.77 | 32.50 / 32.57 | 33.98 / 33.99 | 32.66 / 33.25 |
| Splicing connectors | 20.47 / 19.61 | 19.00 / 16.98 | 20.30 / 17.78 | 20.65 / 24.04 |
| All 561 photos | 32.02 / 31.59 | 31.02 / 30.66 | 32.20 / 31.11 | 31.44 / 31.95 |

Visual distance alone reached 35.70% before alignment, 33.90% after alignment and 33.96% after both corrections. The whole-photo loss helped on bottles but hurt on bags and trays. None of these changes consistently improved recall overall. Correcting shifts and brightness does not address pieces moving independently, rotation, or differences in product composition. We kept both changes experimental.
