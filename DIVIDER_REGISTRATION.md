# When the camera moves

An intact divider can appear missing if it falls outside the strip sampled by the detector. A larger search window can also include a nearby object. The [registration experiment](divider_registration.py) instead estimates how far the whole photograph moved.

For each healthy image we average minimum-channel brightness along rows and columns. Averaging these signatures across 372 training images gives two references. We compare each image with those references at every integer offset. The best match on healthy training views ranged from −4 to +4 pixels in either direction. When both components fall inside the learned range, we keep the original detector output. Otherwise we move the image back, run the learned divider check, and move its mask forward to the input coordinates.

This estimates translation from healthy views using correlation. It has no product coordinates. The [axis predictor](RECURRING_AXES.md) and [presence model](DIVIDER_PRESENCE.md) learn from the training collection. The experiment operates on the divider branch alone.

## Reproduction

Run `python -B -m divider_registration_check "${roots[3]}"` using the paths in [the inventory setup](LIVE_INVENTORY.md). The [evaluation](divider_registration_check.py) starts from the same 310 photos per seed. It aligns the orientation first and creates two translated copies of each image, using zero padding without wrapping. We apply the same translation to the reference masks. The 20-pixel condition clips 22 of 15,464 annotated pixels. We score the visible area only.

The 13 gap photos come from the earlier edge study. This list is used only for scoring. We count warnings separately on the 138 healthy trays and the other 159 test images. The transformed images are simulations on a familiar benchmark. These measurements do not establish robustness to changes in perspective, rotation, or real production cameras.

## Results on tray images

Each pair in the [per-photo results](divider_registration_results.txt) below shows seed 42 followed by seed 7. Mean Dice gives each of the 13 gap images equal weight. The last two columns count healthy photographs with any divider warning.

| Added translation (x, y) | Fixed strips, mean Dice | Registered, mean Dice | Fixed warnings | Registered warnings |
|---|---:|---:|---:|---:|
| Original | 84.94% / 84.58% | 84.94% / 84.58% | 0 / 0 | 0 / 0 |
| +12, −12 pixels | 72.97% / 71.20% | 85.36% / 85.28% | 21 / 21 | 0 / 0 |
| −20, +20 pixels | 2.88% / 3.47% | 85.24% / 85.16% | 137 / 137 | 0 / 0 |

Registration also removed all extra divider warnings on the other 159 photos under these shifts. The effect comes from moving the inspection window with the estimated camera position. The result does not imply that other parts of the scene detector remain accurate after translation.

## Can one neural scoring rule transfer between collections?

The [shared model](shared_registration.py) learns how to combine evidence for each possible offset from −32 to +32. It compares ten row and column summaries of intensity, color variation, edges and texture. The reference comes from 48 evenly sampled healthy training photos per collection. A small network learns from randomly shifted profiles from four collections. The fifth supplies its own reference but contributes no training examples to the network. We repeat this with each collection held out in turn.

The [experiment](shared_registration_check.py) translates each of 305 validation photos twice, replicating pixels at the borders. We measure the difference between the estimates before and after each shift. A success requires an error of at most two pixels on **both** axes. An estimate can track changes accurately while having a consistent bias in absolute position. The [full results](shared_registration_results.txt) report both errors. Run `python -B -m shared_registration_check "${roots[@]}"` to reproduce them.

| Held-out product | Brightness alone | Equal weights | Neural 42 | Neural 7 | Trials |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 100 | 96 | 95 | 96 | 108 |
| Breakfast box | 69 | 71 | 72 | 68 | 124 |
| Screw bag | 17 | 49 | 59 | 47 | 120 |
| Pushpins | 138 | 138 | 138 | 138 | 138 |
| Splicing connectors | 30 | 65 | 62 | 59 | 120 |
| Total | 354 | 419 | 426 | 408 | 610 |

Mean absolute movement error per axis was 3.46 pixels for brightness, 1.88 for equal weights and 2.09 / 2.17 for learned scores. The learned rule exceeded equal weighting in successful trials only at seed 42. The first implementation compares the central portion of each image against the healthy reference. The substantial errors on connectors and bags motivate testing whether that choice discards useful outer boundaries. The shared network is experimental and did not generate the tray results above.

## What information did the central crop lose?

The [comparison](registration_support.py) repeats the same five held-out runs with different parts of each one-dimensional signature. The original method fixes the middle of the incoming image and slides it along the healthy reference. This drops 64 pixels at each end of the incoming signature. Reversing the comparison fixes the middle of the healthy reference instead. We remove 32 pixels at each end of that reference and search the incoming view for the same window. We also try full-length correlation and all three sets of features together.

The table reports translated pairs within two pixels on both axes out of 610. Each error is the average absolute error in measuring the added movement, in pixels per axis. The first number uses equal feature weights, followed by neural seeds 42 and 7.

| Comparison | Successful pairs | Mean error |
|---|---:|---:|
| Central incoming image | 419 / 426 / 408 | 1.88 / 2.09 / 2.17 |
| Central healthy reference | **552 / 541 / 547** | **0.63 / 0.94 / 0.85** |
| Full length | 396 / 382 / 383 | 1.93 / 3.34 / 3.11 |
| All features together | 546 / 334 / 348 | 0.93 / 3.64 / 3.19 |

The largest gains were on bags, where the neural scores rose from 59 / 47 to 112 / 115 out of 120. Boxes reached 124 / 124 in both fits. On connectors only 67 / 70 of 120 shifts passed. The reverse comparison changes the anchor and the length of the window together. This experiment cannot distinguish their contributions. Full-length correlation had lower absolute position error with equal weights but tracked changes less reliably. Training rolls profiles while validation replicates border pixels, which can affect methods using the outer edges.

Equal weights still gave the best overall movement estimate. This check measures translation transfer on healthy images. It does not establish that the models can locate defects in a new product. None of these alternatives changes the default inspector.

The [full results](registration_support_results.txt) include per-collection errors. The summary outputs the successful count, trial count, movement error and absolute position error in that order.

```bash
python -B -m registration_support "${roots[@]}"
python -B -m registration_summary registration_support_results.txt
```

## Learning how far to search

A fixed 32-pixel search can lose track of a product that already sits off center. We formed a reference from 48 evenly sampled good training photographs per collection. We shifted a separate 48 good training photographs by random integer offsets from −24 to 24 pixels on each axis (seed 42). For each axis, we measured which of 12 brightness, color and texture profiles best recovered those changes. The adaptive version also considered search radii of 5%, 10%, 15%, 20% and 25% of the axis length, with a minimum of 25 pixels. Ties favor lower spread on the originals, then smaller windows. The median original offset defines the origin.

We tested all 305 good validation photographs. A success means the estimated change was within two pixels on both axes. The first pair of translations was (12, −12) and (−20, 20). The second was (9, 17) and (−15, −7).

| Approach | First 610 | Second 610 |
|---|---:|---:|
| Fixed 32, equal weights | 553 | 573 |
| Fixed 32, selected profile | 578 | 596 |
| 18% radius, equal weights | 565 | 571 |
| 18% radius, neural pair scoring, seed 42 | 558 | 572 |
| 18% radius, neural pair scoring, seed 7 | 556 | 566 |
| 18% radius, selected profile | 604 | 609 |
| Selected radius and profile | 605 | 610 |

The adaptive method missed three box shifts and two connector shifts in the first set. The neural model learned to reward pairs of positions consistent with the training shift. Direct profile selection performed better. Connector validation informed the exploratory choice of 18% and the squared color feature. These simulations measure relative movement. A consistent error in absolute position can cancel out. We have no evidence yet of a gain in real defect Dice from this experiment. The default detector is unchanged.

Run `python -B -m relative_pose_check` and `python -B -m pose_selection_check` with the five dataset directories as positional arguments. See [comparison records](relative_pose_results.txt) and [adaptive records](pose_selection_results.txt).
