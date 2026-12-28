# Learning where packaging material is missing

The earlier detector completely missed a small chip on the lower edge of breakfast box 001. It found the entire damaged area on box 002 but also highlighted 4,745 healthy pixels. We tested whether a network could learn how far a product normally extends toward the background.

## Learning the outline

For each collection, we estimate a brightness cutoff halfway between the fifth and 95th percentiles of a median healthy image. Along each side of a photograph we look inward and measure the distance to the first bright pixel. We keep stretches at least 80 pixels long where the boundary stays near the outside and the middle 90% of healthy measurements span less than ten pixels. This found three stretches on boxes and five on trays. The other three collections had no qualifying stretches. This approach assumes a relatively dark exterior and consistent framing.

The median healthy profile gives an expected boundary. Subtracting the median offset of each new profile lets the product move a little as a whole. We train a shared one-dimensional convolutional network on 80-pixel sections of these residuals. Simulated cuts have different widths, slopes and depths. Some sections stay intact. The network predicts how many pixels are missing along each line. It sees no real damage annotations during training.

We average over seven neighboring lines. Both the raw and learned depth must exceed their respective highest healthy averages across all participating products. We follow the connected portion of the strongest learned response down to half a pixel. We require the exposed area to have median brightness below half the foreground cutoff. This rejected an orange peel overhanging the edge on box 010. We expand the outline by one pixel to include the transition at the boundary. The widths, brightness checks and expansion are engineered and were chosen after inspecting benchmark failures.

The review fills a blank prediction or replaces a larger warning with a smaller one. This can overwrite an unrelated warning. In a trial using separate calibration limits for each product, the review overwrote a correct logical warning on tray 084 in both runs and introduced one and two healthy tray alarms. A shared limit is more conservative because all photos have the same 640-pixel long edge. Different camera resolutions may require different calibration.

## How much does the neural network contribute?

We simulated curved cuts on healthy validation profiles and measured mean absolute depth error across the entire 80-pixel section. Lower values are better. The pairs give seeds 42 and 7.

| Validation profiles | Raw depth | Shared training | Train on the other product |
|---|---:|---:|---:|
| 186 box sections | 0.572 | 0.503 / 0.472 | 0.470 / 0.505 |
| 345 tray sections | 0.254 | 0.339 / 0.238 | 0.254 / 0.232 |

The neural network improved depth estimation on the simulated box cuts. Tray results were mixed. Training on the other product still uses healthy photos of the target product to find its reference profile and calibrate alarms. This is a limited transfer experiment.

## Results on real products

Only two final predictions changed in each run. The separate comparison using raw residuals also uses the shared healthy limit, background check and one-pixel expansion.

| Photo | Previous Dice | Raw profile Dice | Learned Dice |
|---|---:|---:|---:|
| Box 001 | 0% | 92.23% | 89.96% / 90.11% |
| Box 002 | 33.90% | 89.66% | 92.91% / 92.22% |

On 002, the learned outlines covered 1,160 and 1,180 of the 1,217 marked pixels. Extra pixels fell from 4,745 to 120 and 162. For these two photos, most of the improvement comes from measuring the silhouette. The learned method gained less than 0.003 percentage points in pooled box structural Dice over the raw comparison. Training only on tray profiles also found both box cases after calibration on healthy boxes, but the reverse transfer introduced errors on trays.

Across 90 damaged boxes the mean structural Dice rose from 59.39% and 60.22% to 61.05% and 61.87%. Complete misses fell to 13 and 11. No logical prediction or healthy alarm changed with the shared calibration.

## Reproduction

Set the roots array to the juice_bottle, breakfast_box, screw_bag, pushpins and splicing_connectors directories.

```bash
python -m normal_parts.site_silhouette_check "${roots[@]}"
python -m normal_parts.site_silhouette_results "${roots[@]}"
python -m unittest tests.test_site_silhouette
```

The first command refits the networks and checks proposed masks against saved counts. The second combines them with the archived [previous results](SITE_REBASE.md), checks source annotation areas and recalculates pooled and mean Dice. These results are retrospective. A blind evaluation is still needed.
