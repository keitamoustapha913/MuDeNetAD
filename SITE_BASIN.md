# Learning how far a dark spot extends

The [spot detector](SITE_PIT.md) and [pair classifier](SITE_VALLEY.md) can locate small dark regions. The earlier outline rule used the brightness of the center and the surrounding area. On box 071 that outline extended well into the shadow beside the second mark. On box 060 the center was much darker than the faint damage around it. A single brightness cutoff had difficulty with both.

## Training a local outline network

The healthy landmark detector chose three recurring components in each of 351 training photos. We placed two simulated marks on each of the 1,053 crops. We varied the size, angle, color attenuation and softness of an ellipse and darkened a point inside it. The point can be away from the center of the ellipse. This teaches the network that the darkest pixel need not be the middle of the damaged area.

A small convolutional network sees a 41 by 41 patch. Its inputs describe local brightness, differences from the center and surroundings, color differences and distance from the candidate. It predicts one score per pixel. The mean score from four networks determines the mask. No real defect labels enter training or calibration. The crop scale and the simulation are still designed by hand.

Early trials on random patches of the other products shrank the faint outline too much. An experiment resampling from the original image instead of the component crop did little to fix this. The retained model trains on the healthy component crops for the collection being inspected. We used the benchmark failures to make these choices.

## A separate test of the outline

For each of 186 component crops from 62 healthy validation photos we drew a blurred, darkened polygon with 12 vertices. Both methods received the same point inside the mark. We scored each predicted outline separately and averaged the Dice scores.

| Method | Mean Dice on simulated polygons |
|---|---:|
| Previous brightness rule | 79.77% |
| Networks trained with seeds 42, 7, 13 and 31 | 90.52% |
| Networks trained with seeds 17, 23, 37 and 53 | 90.37% |

These numbers measure segmentation given a known point. They do not measure how often the system finds real damage.

## Results on real defects

| Box | Previous Dice | Primary networks | Repeat networks |
|---|---:|---:|---:|
| 060 | 73.29% | 84.86% | 81.41% |
| 071 | 69.38% | 74.00% | 73.41% |

On 060 the overlap increased from 369 to 468 of 506 marked pixels. On 071 the new mask covered 387 of 550 marked pixels, down from 468. It also included only 109 unmarked pixels, down from 331. Dice improved there because the reduction in false positives outweighed the loss of coverage.

The first incoming run used both outlines. The second kept an existing earlier warning on 060. Mean physical Dice on 90 damaged boxes rose from 59.21% to 59.39% and from 60.17% to 60.22%. No new photos were detected. Only breakfast boxes qualified for this review. [Five-product scores](FIVE_PRODUCT_PROGRESS.md) combine fresh spot predictions on the 275 box photos with earlier archived counts. We reused the healthy landmark detector and the fitted upstream networks. No other category changed. This is a retrospective improvement on two photographs. A blind test is still needed.

## Reproduction

The first command refits the pair network on healthy patches from the last four directories, checks which collections qualify for the spot review and compares the saved counts. The second replays earlier predictions from counts and checks annotation areas against the source masks.

```bash
roots=(.artifacts/cross/breakfast_box "$HOME/Downloads/juice_bottle" .artifacts/cross/screw_bag .artifacts/five/{pushpins,splicing_connectors})
python -m normal_parts.site_basin_check "${roots[@]}"
python -m normal_parts.site_basin_results "${roots[@]}"
python -m unittest tests.test_site_basin tests.test_site_valley tests.test_site_pit
```

For inference pass the shared pairing network to `learn(train, val, seed, pair_net)` in [site_basin.py](normal_parts/site_basin.py). If discovery succeeds, call `refine(image, prior)` after tray alignment in place of the earlier spot review. Both incoming runs share the same four outline networks.
