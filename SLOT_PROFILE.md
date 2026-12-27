# Finding chips on otherwise full-length parts

The [previous detector](SLOT_REPAIR.md) completely missed four damaged trays in each run. Three of the four pins still had a visible needle and nearly normal length. The earlier tests for a short body or a missing extension therefore passed. What changed was the width of one end.

## Learning the normal widths

Align each recurring object using its observed centre and direction. An early colour-based width measurement also shrank on faint but intact objects. We instead compare brightness to 55% of the central brightness of that same object. Measure peak width, width sustained across a short interval, and total bright area separately at each end. The interval length comes from the typical transverse spread of a normal object.

A small neural network predicts the six standardized measurements from position and direction. Training uses 5,580 objects in 372 good photos. We average the two width deficits per end and record the maximum for each end across training and 69 good validation photos. If the previous detector left the image blank and the object count is intact, select the largest deficit above its limit. Highlight the flared region of the normal template at that end, expanded by one pixel.

## Results

The two runs recovered exactly the same three photos. These are counts of pixels in each image.

| Damaged tray | Marked | Predicted | Overlap |
|---|---:|---:|---:|
| 005 | 134 | 266 | 108 |
| 011 | 228 | 265 | 183 |
| 024 | 166 | 191 | 111 |

| Pushpin metric | Before, seeds 42 / 7 | After, seeds 42 / 7 |
|---|---:|---:|
| Structural Dice | 81.47% / 80.58% | 81.79% / 80.91% |
| Mean structural Dice per damaged photo | 74.21% / 72.21% | 76.56% / 74.56% |
| Completely missed damage | 4 / 4 | 1 / 1 |

A control predicting the training mean at each end recovered the same photos with identical masks. The evidence supports measuring width. It does not show added benefit from predicting it with a network. The projection overestimates the chipped area, especially on 005. The remaining miss is a bent tip on 067. Test failures informed development, so these results need blind validation.

## Verification

The recurring component check selected only pushpins in a fresh five-product pass at seed 42. The archived eligibility decisions agree for both seeds. Fresh fits at both seeds produced byte-identical candidate archives to fitting from cached normal measurements and the previous atlas. All logical and good-image predictions stayed unchanged in the five-product replay.

Run from the repository root with the vision environment active.

```sh
python -m normal_parts.slot_profile_results
folder=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.slot_profile_check .artifacts/five/pushpins "$folder" "$seed"
done
python -m normal_parts.slot_profile_results "$folder"
python -m unittest tests.test_slot_profile tests.test_slot_repair tests.test_slot_pair tests.test_slot_surface tests.test_axis_completion
```
