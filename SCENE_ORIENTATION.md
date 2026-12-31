# Following the camera orientation through the full inspection

The [surface recovery model](MARK_FRAME.md) gained a local reference for quarter turns. Earlier parts of the scene detector still looked for inventory and layout violations in the training coordinates. A rotated rectangular image could even have the wrong dimensions for the first check.

A simple comparison with the average photograph chose the wrong orientation for two screw bags and four connectors in their original camera frame. Contents move and defects can change large parts of the picture. A large color difference in a few cells could dominate the comparison.

## Learning which differences are meaningful

Each product supplies its own healthy training images to the same algorithm. We reduce each image to 32 by 32 color cells and estimate each cell's mean and standard deviation. At inspection time we consider the quarter turns that produce the training dimensions.

1. For each possible direction, estimate a single brightness multiplier from the median ratio of the candidate thumbnail to the reference.
2. Divide out that multiplier for comparison only. Divide the remaining differences by the normal variation at each location, with a minimum standard deviation of one intensity level.
3. Average the logarithm of one plus the squared standardized difference. Large differences have less influence than in a squared-error comparison.
4. Send the original full-resolution pixels in the best matching orientation to every stage of the scene detector. Reverse the turn on the final mask.

The multiplier never changes the colors inspected for defects. Rotations use array indexing, so no resampling of image or mask pixels is needed. The reference statistics come from healthy data. The scoring formula and the four allowed directions are engineered.

## Alternatives and failure modes

We also trained spatial weights by ranking each healthy photo above its rotated copy with a random tenth of the cells visible. At seeds 42 and 7 respectively, the resulting weights chose the wrong direction for two and one connector photos. Equal weighting of the standardized cell errors performed better. The production comparison uses equal weights.

Brightness compensation was tested separately on all 1,568 test thumbnails. Multiplying the values by 0.6 caused 124 orientation errors without compensation, including 90 bags, 30 connectors and four boxes. Multiplication by 1.4 with clipping caused 23 errors, all on bags. With compensation there were zero errors in either thumbnail test. This only tests the orientation decision under a simple exposure change.

## Input verification

We tested each image in its original orientation and after 90, 180 and 270 degree turns. We checked both the recovered turn and equality to every original image pixel. The simple average comparison made the same six errors in each orientation. Both the standardized control and the exposure-aware version restored all 7,492 views correctly.

| Product | Healthy validation photos | Test photos | Wrong directions with the mean on original photos | Changed input pixels after alignment at any turn |
|---|---:|---:|---:|---:|
| Juice bottle | 54 | 330 | 0 | 0 |
| Breakfast box | 62 | 275 | 0 | 0 |
| Screw bag | 60 | 341 | 2 | 0 |
| Pushpins | 69 | 310 | 0 | 0 |
| Splicing connectors | 60 | 312 | 4 | 0 |

The [per-split results](normal_parts_scene_orientation_results.jsonl) cover the camera correction alone. Each four-entry array follows the order of the four turns above. A separate scene test checks that alignment precedes the first prediction and the inverse follows the final mask. No change in unrotated Dice is claimed.

## Scope

The model assumes consistent training orientation and the same camera framing. It addresses quarter turns of a whole photograph. Rotating a component within a product can still be a logical defect. A whole product turned in a fixed camera may be indistinguishable from a camera turn. Use `fit_scenes(..., orientation=False)` when the orientation of the entire product is itself under inspection. Symmetric appearances can make the direction ambiguous.

## Reproduction

Use the ordered roots and environment from [the five-product setup](LIVE_INVENTORY.md). The first command checks the orientation decision and recovered detector input pixels. The second runs the full detector on quarter-turned test photos and compares counts after returning masks to the annotation frame. Use `--test-turns 0` for the original orientation and `--without-orientation` to disable the new check.

```bash
python -m normal_parts.scene_orientation_check "${roots[@]}"
python -m normal_parts.live_composition_check 7 "${roots[@]}" --test-turns 1
```
