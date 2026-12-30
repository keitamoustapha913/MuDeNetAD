# Does following detected parts improve localization?

The [full-image region predictor](SITE_REGION_PREDICTION.md) learned to predict healthy appearances, but a fixed region can contain a different object in each photo. This experiment holds crop dimensions and network architecture constant and changes where each crop is taken. One shared procedure fits separate weights on each collection using healthy training images. The results are retrospective.

## Following recurring regions

The [moving member experiment](normal_parts/site_moving_members.py) uses the same recurring region search as the full-image predictor. Complete training sets establish median centers and dimensions over five rounds of minimum-distance assignment. For each new photograph we match observed centers to those expected positions. An unmatched member keeps its expected center with a zero area marker. Surplus candidates are ignored. Assignment uses position, so similar objects can trade identities.

We take an eight by eight color crop from each median center or its current match. A shared network encodes each standardized crop into 16 numbers. A separate linear layer for each member predicts that member's appearance using the sum of the other members' codes divided by the square root of their count. A control uses the training average of each crop. The peer network sees 180 batches of 32 normal images. It excludes the target vector, but neighboring crops can overlap and share pixels.

For each crop we compute the color error norm at each location and its mean over the entire crop. Either measure can start an alarm if it exceeds the healthy validation maximum. The outline includes connected areas above half that limit. The shared threshold uses all members of the collection for each measure. The separate threshold gives each member its own maxima. Missing proposals receive a separate whole-crop warning only when that member was matched in every healthy validation image. Failure to find a proposal can also reflect damage or a change in lighting.

## Results across 1,568 photographs

Pairs give seeds 42 and 7. Pooled scores include healthy predictions. Mean combined Dice gives equal weight to all 993 defective photos. A hit means at least one correct pixel. Rows follow command output order.

| Crop and score | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Mean combined Dice (%) | Hits / 993 | Healthy alarms / 575 |
|---|---:|---:|---:|---:|---:|---:|
| Fixed, average | 21.095 | 31.689 | 22.849 | 5.635 | 138 | 42 |
| Fixed, peers | 22.429 / 21.494 | 32.959 / 29.487 | 23.981 / 22.706 | 5.779 / 5.292 | 150 / 138 | 26 / 28 |
| Fixed, peers with separate thresholds | 22.944 / 22.374 | 18.177 / 16.451 | 22.872 / 22.061 | 7.300 / 7.139 | 213 / 211 | 109 / 119 |
| Moving, average | 22.680 | 34.694 | 24.734 | 7.327 | 179 | 12 |
| Moving, peers | 23.578 / 23.928 | 39.452 / 37.384 | 25.907 / 26.163 | 8.841 / 9.108 | 211 / 214 | 15 / 15 |
| Moving, peers with separate thresholds | 23.494 / 23.219 | 25.226 / 25.759 | 24.673 / 24.492 | 10.066 / 9.928 | 286 / 283 | 84 / 81 |
| Missing only | 7.842 | 4.707 | 7.528 | 2.743 | 59 | 0 |
| Moving, peers and missing | 23.487 / 23.796 | 39.889 / 37.799 | 25.898 / 26.116 | 9.296 / 9.559 | 225 / 228 | 15 / 15 |

With shared thresholds, tracking improved on fixed peer prediction by 61 / 76 hits while eliminating 11 / 13 healthy alarms. The moving average control alone reached 179 defects. Peer prediction added 32 / 35 hits and three healthy alerts to that control. Missing warnings added five logical and nine structural hits to the shared moving predictor in each run, with no additional healthy alerts.

Separate thresholds generated 76 of 84 first-run moving false alarms on pushpins alone. With fifteen members there are many opportunities to exceed an individual limit. Sharing thresholds across members reduced those 76 alarms to ten but also reduced logical pushpin hits from 30 to seven.

## What can the crops cover?

For analysis only, count every annotated pixel inside any crop as correctly predicted, with no false positives. This gives an upper bound for a detector restricted to those crops even if it could draw arbitrary pixel outlines. It is more generous than the eight by eight model. Each entry is mean Dice per defective photo.

| Product | Logical fixed (%) | Logical moving (%) | Structural fixed (%) | Structural moving (%) |
|---|---:|---:|---:|---:|
| Juice bottles | 63.91 | 61.30 | 72.21 | 69.42 |
| Breakfast boxes | 99.31 | 94.22 | 97.12 | 97.48 |
| Screw bags | 33.58 | 32.72 | 34.11 | 32.44 |
| Splicing connectors | 19.91 | 20.23 | 34.18 | 31.82 |
| Pushpins | 86.18 | 95.53 | 97.82 | 93.98 |
| All five | 56.88 | 56.83 | 67.49 | 65.45 |

Moving crops reached some annotated pixels in 512 of 561 logical cases and 342 of 432 damaged cases. The detector must look beyond those crops to localize the other 139 defects. A second problem is visible on pushpins. The crops can cover almost all of the logical defect area, but the model rarely recognizes it.

## Combining whole-image and member predictions

We preserve every nonempty warning from the full-image region network using its direct error norm. Only when that model returns no pixels do we apply the listed fallback. The enlarged models are refit from the same photos. One adds the 95th percentile of training center displacement to each side along each axis. Another doubles both dimensions. Each dimension is capped at 128. All crops still yield eight by eight measurements, so wider coverage reduces detail.

| Fallback | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Mean combined Dice (%) | Hits / 993 | Healthy alarms / 575 |
|---|---:|---:|---:|---:|---:|---:|
| None | 34.960 / 35.086 | 6.228 / 6.976 | 31.510 / 31.659 | 9.237 / 9.229 | 178 / 170 | 33 / 29 |
| Fixed peers | 36.257 / 35.978 | 23.269 / 24.022 | 35.183 / 34.753 | 11.726 / 11.286 | 247 / 233 | 48 / 48 |
| Moving peers | 37.608 / 37.666 | 26.957 / 29.309 | 36.861 / 36.942 | 13.893 / 13.978 | 291 / 285 | 47 / 43 |
| Missing only | 35.138 / 35.274 | 6.921 / 7.807 | 31.770 / 31.936 | 10.284 / 10.276 | 207 / 199 | 33 / 29 |
| Moving peers and missing | 37.418 / 37.467 | 27.236 / 29.594 | 36.750 / 36.827 | 14.216 / 14.301 | 302 / 296 | 47 / 43 |
| Displacement margin | 36.766 / 38.426 | 25.008 / 29.740 | 35.899 / 37.616 | 13.070 / 13.556 | 279 / 277 | 41 / 34 |
| Double size | 33.528 / 33.179 | 16.906 / 17.446 | 31.063 / 30.882 | 11.983 / 11.989 | 281 / 276 | 44 / 47 |
| Moving peers, missing and margin | 36.479 / 38.010 | 24.818 / 28.605 | 35.557 / 36.997 | 14.435 / 14.780 | 316 / 314 | 52 / 45 |
| Moving peers, missing and double size | 33.930 / 33.816 | 20.104 / 20.759 | 32.054 / 32.123 | 13.785 / 14.153 | 333 / 335 | 56 / 60 |

Replacing fixed peers with moving peers increased hits by 44 / 52 at one / five fewer healthy alarms. Adding missing regions then recovered another 11 photos per run without additional healthy alerts. The improvement is concentrated in juice bottles and breakfast boxes. For moving peers plus missing, logical hits were 96 / 95 bottles, 54 / 55 boxes, 7 / 6 bags, 30 / 27 connectors and 11 / 11 pushpin trays. The whole-image model alone already reached the same logical connectors. Most additional false alarms came from pushpins. The existing hybrid remains unchanged.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_moving_members "${roots[@]}"
python -m normal_parts.site_moving_members --combined "${roots[@]}"
python -m unittest tests.test_site_moving_members tests.test_site_region_prediction tests.test_site_set_completion tests.test_site_grid_resolution tests.test_site_transfer_residual
```

The first run from disk reproduced the standalone comparison before adding the coverage printout. For the combined comparison, refitting both networks and wider variants from cached image grids and region assignments reproduced the prototype's predicted areas, reference areas and overlaps for all 1,568 photos, nine variants and both seeds. A fresh combined run from disk reproduced the nine reported comparisons at both seeds.

## Does a moving member contain the right amount of material?

The crop coverage bound for pushpin trays exceeds 95% mean logical Dice, yet the combined detector with moving and missing controls reached only 11 of 91 logical trays per seed. The object can move within a compartment. We tested keeping the distribution of color values while removing their order inside each crop. This deliberately sacrifices information about exact location.

Run with `--combined --colors` to apply the following alternatives only when the full-image, moving and missing checks are all silent. With `--colors` alone the starting point omits the full-image check. Each alternative measures a single error norm over all 192 values in each eight by eight crop. It highlights the entire crop when the norm exceeds the largest healthy validation norm across all members. We compare the same peer model and the training average. Each network uses the same dimensions, initialization and batch order.

The original representation keeps pixel positions. The sorted representation sorts each color channel independently. The final variant sorts brightness, channel range and red minus blue, multiplying the latter two by four before standardization. The derived channels are a separate feature choice. The sorting comparison between the original and sorted color channels needs no change of features.

| Fallback after combined detector | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Mean combined Dice (%) | Logical hits / 561 | Healthy alarms / 575 |
|---|---:|---:|---:|---:|---:|---:|
| None | 37.418 / 37.467 | 27.236 / 29.594 | 36.750 / 36.827 | 14.216 / 14.301 | 198 / 194 | 47 / 43 |
| Original, average | 37.510 / 37.278 | 28.780 / 31.076 | 37.108 / 36.962 | 14.477 / 14.533 | 199 / 196 | 48 / 44 |
| Original, peers | 37.418 / 37.467 | 27.236 / 29.594 | 36.750 / 36.827 | 14.216 / 14.301 | 198 / 194 | 47 / 43 |
| Sorted, average | 37.626 / 37.117 | 22.261 / 23.806 | 35.654 / 35.230 | 15.277 / 15.215 | 228 / 223 | 54 / 50 |
| Sorted, peers | 39.818 / 40.565 | 25.793 / 28.368 | 38.589 / 39.171 | 15.832 / 16.052 | 232 / 228 | 55 / 49 |
| Derived, average | 37.410 / 36.954 | 21.715 / 23.070 | 35.954 / 35.635 | 16.061 / 15.956 | 242 / 236 | 65 / 61 |
| Derived, peers | 38.717 / 39.199 | 26.410 / 26.735 | 37.750 / 37.885 | 15.927 / 16.241 | 240 / 239 | 52 / 53 |

Sorting recovered 34 logical photos per run over the original peer fallback. On pushpins alone, logical hits rose from 11 / 11 to 39 / 41 and logical Dice rose from 3.489 / 5.266% to 36.769 / 40.712%. Healthy tray alarms rose from 24 / 26 to 30 / 32. Sorting with the training average already reached 32 trays per run. Both the representation and learned context contribute. The added whole-crop alarms hurt pooled structural performance, so this remains an optional diagnostic. Refitting the sorted and derived classifiers from cached grids reproduced all prototype pixel counts for the four corresponding variants at both seeds. The final fallback scores used the ordered, checked pixel counts from those runs.
