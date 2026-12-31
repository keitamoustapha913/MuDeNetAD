# Finding tears on moving labels

A label can move farther between healthy photographs than the width of a tear. Comparing the same point in two photos can then compare paper with glass. We first line up each label with a healthy example. This lets the detector check the same part of the printing each time. Matching the whole panel also works when a tear breaks the outline.

## What the detector learns

The detector searches healthy images for recurring rectangles. It found two groups on bottles with 329 and 282 observations in 335 training photos. It grouped the bottles by color into three sets of 112, 111 and 112. For each panel and color group, it builds an average picture and refines the alignment twice. The search uses translation and small rotations. The detector receives no product names or label coordinates.

We reused the [connector exercise](PART_DISPLACEMENT.md). The network practices finding small areas shifted artificially within healthy examples. At inspection time it proposes regions of damage. We check whether any proposed pixel has unusually strong local texture, measured over a seven-pixel square. We allow for three pixels of alignment error in each direction and set the cutoff from healthy training and validation examples. We keep the connected region around the strongest qualifying pixel on each panel. Existing nonempty predictions always take priority.

## What changed during development

Color evidence alone raised three false alarms on healthy bottles in each exploratory run. Texture confirmation cleared them. The strongest healthy bottle response was close to the limit at 8.66 versus 8.91. In a separate exploratory check, thresholding texture alone outlined only part of several tears. On photo 077 its Dice was 19.28% compared with 91.74% for the network outline in run 42.

The first version also flagged a healthy pushpin tray in run 42. The first correction required the spread of panel centers to exceed one texture window. We measure spread as the square root of the sum of horizontal and vertical variances. It was around four pixels for the tray compartments and thirteen for bottle labels. Only bottles qualified across the five products. This rule could exclude damage on stationary panels or admit camera motion. We chose it after seeing the false alarm.

## Learning when alignment helps

The seven-pixel rule depends on magnification. We replaced it with a [small network](normal_parts/panel_motion.py) that practices moving each healthy panel into place. It sees a wide crop reduced to 24 by 24 pixels and predicts horizontal and vertical shifts. We use a differentiable sampler so the network can learn from the difference between the shifted crop and the training template. It receives no target coordinates for those shifts.

For each panel and appearance group, we compare three predictions on separate healthy validation images.

1. Leave the crop fixed and compare it with the average fixed training crop.
2. Apply the predicted shift and compare the result with the aligned training template.
3. Give each image the shift predicted for the preceding image, wrapping around at the start.

We keep the panel if the predicted shift removes more than half the mean squared error of the fixed comparison and beats the mismatched shifts. The majority criterion is a design choice informed by the observed difference between trays and labels. It still needs independent validation. We require at least two validation images for the comparison.

| Healthy validation examples | Error reduction with seed 42 | Error reduction with seed 7 | Selected in both |
|---|---:|---:|---:|
| Bottle labels across three appearances | 56.6–90.6% | 55.9–90.8% | 6 of 6 |
| Tray compartments | 18.2–36.1% | 19.5–36.2% | 0 of 4 |

Mismatched shifts increased the error above the fixed baseline for all ten groups in both runs. The network chooses which panels to inspect. Template matching and rotation correction still align the test photos. Both selector seeds reproduced the previously archived proposal counts byte for byte for both segmentation seeds across all five products. Localization scores stayed unchanged.

### Magnification check

We kept panel discovery and appearance assignments fixed and resized the images, centers and templates for the selection exercise alone. Halving bottle dimensions reduced the two center spreads to 6.72 and 6.75 pixels. Doubling tray dimensions raised the four spreads to 7.16–8.00 pixels. The previous rule would reverse all ten decisions. With seed 42, learned alignment still explained 61.6–91.7% of bottle error and 21.1–35.1% of tray error. All ten decisions held. This checks sensitivity to size within the selector. It does not test discovery, defect localization at new resolutions or generalization to unfamiliar products.

## Results and reproduction

The two runs recovered eight and seven previously missed bottles. Both now touch the annotated damage in 91 of 94 photos. Run 7 already covered photo 070. Both still miss 018, 049 and 084. See the [five-product comparison](FIVE_PRODUCT_PROGRESS.md#moving-labels).

Run from the repository root in the vision environment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -m normal_parts.panel_displacement "${roots[@]}" | cmp - normal_parts_panel_displacement_results.json
python -m normal_parts.panel_displacement --motion-seed 7 "${roots[@]}" | cmp - normal_parts_panel_displacement_results.json
python -m normal_parts.panel_motion_scale ~/Downloads/juice_bottle 0.5
python -m normal_parts.panel_motion_scale .artifacts/five/pushpins 2
python -m normal_parts.panel_displacement_results "${roots[@]}"
python -m unittest tests.test_panel_displacement
```

The archive holds the texture cutoff and pixel counts for each nonempty proposal. The replay uses earlier counts from the indentation experiment and checks annotation sizes. The new networks use seeds 42 and 7 with shared discovery. These are retrospective measurements on familiar images. A blind test is still needed.
