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
