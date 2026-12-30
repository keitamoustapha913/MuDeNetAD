# Learning what lies between repeated items

The experimental detector found some correct pixels on all 83 logical breakfast boxes but missed 27 and 29 of 90 damaged boxes. Some damaged areas extend across the tray between the food items. A detector looking at item interiors has little chance of covering those areas.

## Learning the surface from normal positions

The [earlier reflection experiment](SITE_GAP_REFLECTION.md) separated the exposed surface by low color saturation. We tested whether proximity to the automatically discovered components can teach the system which colors belong to the exposed surface, without specifying the tray color or the compartment coordinates.

The [new review](normal_parts/site_gap_context.py) uses the existing layout search and component scale estimates. On breakfast boxes it found a region with three repeated items and a typical radius of 29 pixels on the 256 by 192 grid. Every sixth training photo supplies two groups of pixels within that region.

* Pixels closer than 0.6 radii to a detected center are examples of item interiors.
* Pixels farther than 1.2 radii from every center are examples of exposed surface.

We estimate a linear discriminant from the two groups' mean colors and covariances. It learns which combination of blue, green and red best separates those examples. The detected centers and these distance rules supply imperfect labels. We erode the resulting surface mask by three pixels before examining reflections.

The existing reflection network learns from simulated bright arcs on healthy images. A separate control uses narrow bright ridges directly. Both average their responses across a square whose width is the estimated item radius at working resolution, 72 pixels here. Each response must exceed its own highest value across all 351 normal training and 62 normal validation images. The outline includes eligible surface pixels above half of the peak. The agreement rule keeps the ridge outline only when the network also proposes a region that overlaps it. Only empty predictions can change.

## Controls before applying the existing detector

The saturation version of the neural detector proposed seven structural outlines and two logical outlines per seed. The two logical outlines overlapped the annotations only slightly, with about 0.6% Dice. Learning the surface colors retained the seven structural proposals and removed both logical proposals. Neither version flagged any of the 102 healthy test boxes. The learned version produced lower Dice on some individual proposals, including photo 014 where it fell from about 16% to 6%.

The direct ridge control flagged structural photos 006, 014, 019, 022 and 030. The network flagged 006, 014, 015, 018, 019, 021 and 022 at both seeds. Replaying the saved implementation with the fitted networks reproduced all 19 masks pixel for pixel.

On 62 validation photos with synthetic highlights, the direct ridge control detected 21 edits. The networks detected 41 and 33. Agreement detected 21 edits in both runs. Every alarm touched at least one edited pixel. We used the original validation photographs in threshold calibration, then applied `site_gap_reflection.synthesize` in sorted order with one NumPy generator seeded at 413. Edits can land outside the eligible surface. These counts do not measure performance on independent defects.

## Applicability

The same region search found no eligible cells on screw bags, pushpins or splicing connectors. On bottles it found six apparent items in a small region. Running the network there produced three false alarms on healthy bottles at seed 7. The ridge control also flagged one logical bottle. None of these four proposals passed the agreement check. The same check applies across products without inspecting their names. It avoids the three healthy alarms in this comparison, at the cost of lower sensitivity to synthetic edits. The choice of agreement and outline used benchmark feedback.

## Breakfast-box replay

We independently reran the regional detector including its later reviews on all 275 test photos. It reproduced the earlier pooled and mean scores. We then applied each method separately to the same empty predictions. Pairs show seeds 42 and 7.

| Method | Pooled structural Dice | Mean Dice over 90 damaged boxes | Misses | Pooled combined Dice |
|---|---:|---:|---:|---:|
| Previous | 87.992 / 86.716% | 49.575 / 47.048% | 27 / 29 | 91.379 / 90.930% |
| Ridge | 88.274 / 87.001% | 51.330 / 48.803% | 24 / 26 | 91.442 / 90.993% |
| Neural | 88.161 / 86.892% | 51.083 / 48.567% | 24 / 26 | 91.415 / 90.968% |
| Agreement | 88.274 / 87.001% | 51.330 / 48.803% | 24 / 26 | 91.442 / 90.993% |

All three methods recovered the same three empty predictions. No logical or healthy counts changed. At both seeds the agreement method produced the following counts.

| Photo | Predicted pixels | Annotated pixels | Overlap |
|---|---:|---:|---:|
| 006 | 6,301 | 14,560 | 5,650 |
| 019 | 4,556 | 1,466 | 1,466 |
| 022 | 4,409 | 8,878 | 3,658 |

The network did not improve Dice over the ridge control on these boxes. Taking the union or intersection of both outlines also performed worse. Photo 019 illustrates the remaining boundary problem. The detector covered the entire defect but also marked 3,090 normal pixels. The scores above are for this category only. A complete run of the new option is pending.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order. Compare with `--endpoint-circle`. The new option reports each control before selecting agreement. For the saturation control call `site_gap_context.review(images, group, learned=False)` on the same images.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --gap-context "${roots[@]}"
python -m unittest tests.test_site_gap_context tests.test_site_gap_reflection
```

## Fresh verification on bottles

The bottle stage of a new `--gap-context` run confirmed three healthy alarms with the network alone at seed 7. Agreement removed all three. Pooled combined Dice after agreement was 85.961 / 85.989% and no healthy bottles were flagged at either seed.

## Fresh verification on breakfast boxes

The full `--gap-context` evaluation completed the breakfast box stage. The agreement check reproduced 51.330 / 48.803% mean structural Dice with 66 / 64 of 90 damaged boxes overlapping. Pooled structural Dice reached 88.274 / 87.001%. All 83 logical cases overlapped, and none of 102 healthy boxes triggered an alarm. Combined Dice reached 91.442 / 90.993%. On boxes the ridge control matched the agreement check, while the neural check alone reached 51.083 / 48.567% mean structural Dice. This confirms the box results only. The later item-position review runs separately.

## Fresh verification on screw bags

The screw bag stage reproduced the [full-circle results](SITE_ENDPOINT_CIRCLE.md#fresh-verification-on-341-screw-bags) with the ridge, neural and agreement reviews. Combined Dice remained 92.157 / 92.186% with 216 of 219 defective bags overlapping and zero healthy alarms in both runs.

## Complete five-product verification

The full gap-context evaluation completed all 1,568 photographs. Pairs show seeds 42 and 7. All 15 pooled thresholds passed in both runs. The agreement rule retained the three additional damaged breakfast boxes per run without changing the reported scores on other categories.

| Product | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Mean combined Dice per defective photo (%) |
|---|---:|---:|---:|---:|
| Juice bottle | 85.925 / 85.976 | 86.182 / 86.070 | 85.961 / 85.989 | 78.072 / 78.097 |
| Breakfast box | 92.428 / 92.254 | 88.274 / 87.001 | 91.442 / 90.993 | 69.700 / 68.249 |
| Screw bag | 92.285 / 92.327 | 85.870 / 85.224 | 92.157 / 92.186 | 80.701 / 81.240 |
| Splicing connectors | 93.424 / 93.310 | 86.845 / 86.640 | 93.084 / 92.966 | 72.093 / 71.681 |
| Pushpins | 91.854 / 91.480 | 85.745 / 85.466 | 91.751 / 91.380 | 82.266 / 81.505 |
| All five | 91.609 / 91.535 | 87.503 / 86.641 | 91.199 / 91.043 | 76.758 / 76.418 |

The detector overlapped all 561 logical cases and 367 / 364 of 432 damaged products. Neither run flagged any of the 575 healthy products. Mean structural Dice reached 66.419 / 65.647%. This retrospective hybrid checkpoint precedes the item-position review.
