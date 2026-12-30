# When the inventory and the visible damage disagree

An inventory detector can mark both screws when a small break is actually on a nearby part. In one run the model marked 12,880 pixels on a bag with a 216-pixel break. None overlapped. The network that looks for broken rims could identify the break, but a previous warning kept it from running.

The optional `--inventory-conflicts` comparison starts from [surplus profiles](SITE_LENGTH_CONTEXT.md#reviewing-an-apparent-extra-part). It reuses the fitted [accounting model](SITE_PAIR_ACCOUNTING.md), including the texture classifier and the neural network trained on simulated breaks. It needs no new labels.

## Comparing the evidence

First check whether two familiar lengths can be located independently at multiple brightness levels. Keep the existing warning if the pair cannot be located or if the warning is larger than the combined area of the expected parts. Also protect large warnings when the compact inventory is uncertain.

1. For a smaller candidate warning we check the rims again. A nonempty, more localized prediction from the simulated damage model can replace the earlier warning. On the example above this marked 178 pixels, including 170 of the damaged pixels.
2. For a warning about the ends of two parts we reconstruct the original tip mask and compare it pixel by pixel with the initial inventory prediction. We require the current area to match as well. If a separate contour measurement finds both expected lengths, we check that neither endpoint is so close to another part that the contour may include that part. With confident compact detections and little unexplained material we can clear the alarm. When unusually much material remains, mark that region instead.
3. For an isolated unexplained patch we expand from the high-confidence pixels through connected regions where the learned foreground probability exceeds one half. A buffer around expected parts limits spillover. We close small gaps before and after restoring image resolution. Extending without a buffer sometimes joined a small defect to tens of thousands of unrelated pixels. A graph cut initialized from the predictions often reduced the mask to a few bright reflections.

The candidate checks use prediction areas only. The scorer alone uses the annotated areas and intersections. Equal areas after intermediate reviews do not guarantee that the same pixels survived. The comparison order, buffers and confidence rules are engineered. Test errors informed development.

## Reproduction

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.site_inventory_route --inventory-conflicts .artifacts/cross/screw_bag
```

## Results on 341 screw bags

Pairs give training seeds 42 and 7. Structural Dice includes warnings on healthy products. The mean gives each of the 82 damaged bags equal weight.

| Stage | Structural Dice (%) | Mean Dice per damaged photo (%) | Physical hits | Healthy alarms |
|---|---:|---:|---:|---:|
| Surplus profiles | 69.883 / 65.411 | 54.708 / 53.785 | 65 / 62 | 2 / 0 |
| Broken rim | 70.180 / 68.806 | 55.568 / 55.160 | 65 / 63 | 2 / 0 |
| Independent pair | 70.884 / 70.944 | 55.568 / 56.043 | 65 / 64 | 1 / 0 |
| Connected material | 71.843 / 72.046 | 56.250 / 56.827 | 65 / 64 | 1 / 0 |

Logical Dice reached 94.816 / 91.007% and combined Dice reached 94.367 / 90.648%. The number of logical hits stayed at 117 / 109 of 137. Some smaller masks lost true pixels. For example, on damaged bag 028 the first run reduced the predicted area from 930 to 410 pixels and retained 335 of the original 437 overlapping pixels.

## Learning which end is missing

The optional `--end-roles` experiment adds a review when only one expected length has at least three contour observations within 6% of its usual size. We compare the remaining candidate to the other learned length. We protect existing small predictions up to the area of a square whose side is the estimated attachment length.

The [endpoint detector](SITE_BARE_ENDS.md) learns from 332 aligned normal spans and 1,034 proposals that look short on normal images. It scores whether both ends of a shortened span look like free tips. Two nearby proposals must agree and their score must exceed zero and the strongest agreement in normal validation. This detector alone leaves two possible locations.

We also train a small neural network on the ends of the same normal spans. The provisional orientation comes from the wider end of the aligned normal contour. The network learns to tell the two roles apart using brightness, reflections and texture near each endpoint. If it recognizes an attached end, we extend the opposite end to the expected length. If neither looks attached, we keep both possible regions. This fallback can mark a second, incorrect location. Component proportions, sampling windows, confidence rules and the two-length assumption are still engineered.

| Endpoint comparison | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Mean combined Dice per defective photo (%) |
|---|---:|---:|---:|---:|
| Incoming | 94.816 / 91.007 | 71.843 / 72.046 | 94.367 / 90.648 | 65.273 / 61.551 |
| Mark both possible ends | 94.802 / 91.858 | 72.569 / 72.790 | 94.357 / 91.484 | 66.891 / 63.431 |
| Use learned roles | 94.846 / 91.903 | 72.958 / 73.170 | 94.411 / 91.537 | 67.603 / 64.130 |

Both endpoint variants changed ten predictions in each run. They recovered four logical cases per seed and three / four physical cases. The directional classifier improved outline precision on aggregate without changing the number of hits. Mean structural Dice reached 58.838 / 59.693%. Fourteen damaged bags still had no overlap in each run.

The full command above refitted the inventory and reproduced the conflict comparison at both seeds. We separately refitted the endpoint models from normal images, reloaded all 341 test photos, and replayed the endpoint comparison using the preceding counts. Replace `--inventory-conflicts` with `--end-roles` to run both stages together.

## Learning the depth of an edge cut

Two damaged bags had a complete inventory and no warning. Their silhouettes bent inward along the edge. A fold in healthy packaging can produce a similar bend. We tested whether learning from simulated cuts could separate damage from normal variation.

The optional `--edge-depth` review keeps every existing nonempty prediction. It uses the same inventory qualification as the endpoint review. We rechecked all five normal training sets. Only screw bags passed the initial mode test with a score above 0.5.

1. Estimate the background from the image border and extract the largest bright connected silhouette. Fit a straight line to each side, repeatedly excluding distant points. Record how far the actual boundary lies inside each line.
2. Add random curved indentations to profiles from 360 healthy training photos. A one-dimensional convolutional network learns to predict the added depth at each location. For comparison, the raw baseline uses the measured distance from the fitted line.
3. Average each estimate over 48 pixels at the working resolution. Each method must exceed its own largest response on the training and 60 validation photos. Restore the strongest connected interval to image coordinates and fill the gap between the observed edge and its estimated original position.

The first prototype used a fixed fraction of each side and validation examples alone for calibration. It would have triggered on eight healthy test bags with empty predictions in seed 42. A common span in image pixels makes short and long sides comparable. Including training profiles in calibration protects against rare normal folds.

| Method | Structural Dice (%) | Mean per damaged bag (%) | Damaged bags with overlap | Healthy alarms |
|---|---:|---:|---:|---:|
| Endpoint review | 72.958 / 73.170 | 58.838 / 59.693 | 68 / 68 | 1 / 0 |
| Raw distance | 73.853 / 74.071 | 59.917 / 60.772 | 69 / 69 | 1 / 0 |
| Learned depth | 74.294 / 74.553 | 60.879 / 61.775 | 70 / 70 | 1 / 0 |

Pairs show seeds 42 and 7. Both methods recovered structural image 015. Only the network recovered 012, with 1,126 / 1,116 overlapping pixels out of 1,544. On 015 the raw estimate covered slightly more true pixels. No logical prediction changed. The neural advantage rests on one additional example, with a score only about 0.07 / 0.10 pixels above the cutoff. Twelve damaged bags still had zero overlap in each run.

The replay refitted the edge models and evaluated 341 photos at each seed, keeping previous counts for the other four products. The silhouette, straight sides, synthetic cut shapes and scoring window are engineered assumptions. We used test failures to guide design. This comparison cannot establish performance on unseen products.

To run the entire screw bag comparison from scratch, use the reproduction command above with `--edge-depth` in place of `--inventory-conflicts`.

## Estimating the window from normal bends

Using a fixed 48-pixel window made the result on 012 sensitive to the random seed. We varied only the edge network initialization and synthetic examples over seeds 0 through 8 and 42. We kept the two previous endpoint runs fixed and checked scores on images with an empty prediction in either run. These are ten edge fits on the same images, not ten independent evaluations of the entire pipeline.

The `--edge-span` option estimates a common averaging width from healthy training profiles. For each side, find the largest inward bend and measure the connected interval above half its height. Average these widths and round to the nearest pixel. The mean was 29.21 pixels, giving a 29-pixel window. Recompute the maximum healthy score for every method and span.

| Window | Neural scores above cutoff on 012 | Neural scores above cutoff on 015 | Raw distance above cutoff |
|---|---:|---:|---|
| 48 pixels | 3/10 | 10/10 | 015 only |
| Estimated from training | 10/10 | 10/10 | Both |

The smallest neural margin on 012 was 0.025 pixels at the estimated width. With a 20-pixel window, one logical case also triggered at the wrong location in both main runs. These comparisons informed the choice of estimator.

| Estimated span | Structural Dice (%) | Mean per damaged bag (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Neural depth | 74.289 / 74.540 | 60.873 / 61.762 | 94.432 / 91.560 |
| Measured depth | 74.356 / 74.578 | 60.941 / 61.796 | 94.433 / 91.561 |

The two-seed replay reloaded the normal and test images through the new review and reused the incoming endpoint counts. Only 012 and 015 changed. On 012 the measured depth recovered 1,266 of 1,544 pixels. On 015 it recovered 2,065 of 2,482. Neither method added healthy alarms. This comparison removes the apparent advantage of neural depth at the fixed width. The final column of predictions for `--edge-span` uses measured depth. Use that flag in place of `--edge-depth` to reproduce the comparison.

## Predicting color from texture

The edge span run missed 12 damaged bags in each seed. Even giving those pictures perfect masks while leaving all other predictions unchanged would yield only 79.54 / 79.84% structural Dice. We therefore looked at the outlines of defects we already detected. The previous material review followed connected foreground texture and sometimes included reflections or cut off part of an object.

We first tried learning boundaries from simulated shapes pasted onto normal images. This often shrank real objects too much. A second approach learns the usual color of each kind of surface from 360 healthy training photos. It samples 512 locations per photo in the learned inventory area. The network predicts the mean and absolute deviation of two color differences from local brightness, contrast and variation. It receives no defect masks.

The review retains the connected material masks produced during inventory conflict resolution. A candidate must still match the area of the current prediction. An equal area alone cannot prove mask identity. Inside and near that mask we compare observed color to the network's estimate, allowing greater differences on surfaces where color is hard to predict. The farther outside the original outline, the stronger the evidence required. A control uses the same boundary procedure with color standardized over all sampled locations, ignoring texture.

| Method | Structural Dice (%) | Mean per damaged bag (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Incoming | 74.356 / 74.578 | 60.941 / 61.796 | 94.433 / 91.561 |
| Global color | 74.963 / 75.122 | 61.313 / 62.119 | 94.448 / 91.573 |
| Color given texture | 75.542 / 75.497 | 61.653 / 62.340 | 94.456 / 91.578 |

In the replay at seeds 42 and 7 we reconstructed the eight changed material outlines and checked their predicted areas and overlap against the previous counts before refitting the new model. All eight individual Dice scores improved in both runs. The learned review added 1,913 / 1,516 true pixels while removing 1,330 / 948 false pixels. No logical or healthy result changed. Both runs still overlapped 70 of 82 damaged bags.

The median score multiplier, neighborhood sizes and distance penalty are engineering choices informed by retrospective experiments. This is a local refinement and cannot find a completely missed object. To reproduce the three columns from scratch use the reproduction command above with `--refine-material`.

## Following a color change

The healthy color histogram already detected 13 unusual patches. Some contained shiny or shaded areas where the exact pixel colors occurred in healthy images. The histogram missed those parts. For example, on structural image 057 only 2,892 of 5,613 annotated pixels overlapped the incoming prediction.

The optional `--color-direction` review keeps the connected material refinement above. On the separate rare color warnings it estimates the average color change in the original mask. It projects nearby colors onto this direction, smooths over five pixels and retains connected regions touching the original mask with a projection above one third of the original average. Growth is limited to half the learned compact component scale. Without a local limit, matching colors sometimes spread into normal parts of the image.

We compared three ways of defining the direction. The first uses the two observed color differences directly. The second subtracts the color expected by the texture model. The third scales the subtraction by the ratio of the magnitude of the mean predicted color to that of the mean residual, capped at one. This reduces the correction when the observed shift dominates the expected color.

| Screw bag method | Structural Dice (%) | Mean per damaged bag (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Connected material refinement | 75.542 / 75.497 | 61.653 / 62.340 | 94.456 / 91.578 |
| Observed direction | 77.233 / 77.203 | 63.575 / 64.262 | 94.487 / 91.609 |
| Subtract full expected color | 77.050 / 77.006 | 63.314 / 63.903 | 94.484 / 91.605 |
| Scale the correction | 77.271 / 77.259 | 63.635 / 64.351 | 94.488 / 91.611 |

The replay refitted the exterior reference and texture models, checked the 13 rare masks against the incoming areas and intersections, and reused those fits for the scaled comparison. The first five policy columns matched the preceding replay exactly. The scaled correction improved 13 / 12 of these 13 outlines. On structural image 056 seed 7 declined from 68.90% to 66.77%. Logical and healthy predictions were unchanged. We retained the other four products' counts.

Most of the gain comes from following the color change. Scaling the neural correction adds only 0.038 / 0.056 percentage points over the observed direction. Test failures informed the choice of thresholds and scaling. The procedure checks that the current area matches the saved warning, which does not guarantee pixel identity. This is a retrospective comparison on a small sample. To rerun all six policies use `--color-direction` in the reproduction command.

## Finding objects in empty predictions

Two complete misses had different causes. Structural image 081 contains a thin metal object. A neural classifier trained on [simulated strips](SITE_THREAD.md) gave its edge pair scores of 5.35 / 5.20. Strong edges elsewhere in normal images set the maximum healthy pair scores to 6.32 / 7.16. When we required the candidate midpoint to lie in the area learned from normal component locations, the healthy limits fell to 3.97 / 4.16. The resulting trace covered 998 of 1,161 true pixels with 1,250 predicted. A separate neural outline trained on simulated strips covered only 658 / 854 true pixels at the default probability threshold, so we retained the trace.

Structural image 050 contains a green loop. Its colors were not individually rare enough to trigger the earlier warning. The new check counts pixels in bins of brightness and two color differences after smoothing. For each bin it sums the positive excess above twice the largest normal count plus a smoothing allowance of 25 pixels inside the doubling. For calibration each healthy training photo is compared with the remaining photos. Validation uses the entire training reference. The second highest count gives the leave-one-out maximum wherever the current photo can have positive excess.

The largest healthy excess was 472. The loop scored 608. A simpler peak ratio also flagged an unrelated area of a logical case in one seed. Summing excess instead recovered only the loop among remaining empty predictions. Starting with the overrepresented pixels, we retained connected pixels showing at least half the average color change from gray in the same direction. Overlap rose from 960 to 1,756 of 1,903 pixels. The final prediction covered 2,191 pixels.

| Cumulative review | Structural Dice (%) | Mean per damaged bag (%) | Damaged bags with overlap |
|---|---:|---:|---:|
| Incoming or whole-image edge pairs | 77.271 / 77.259 | 63.635 / 64.351 | 70 |
| Pairs in the learned inventory area | 77.627 / 77.618 | 64.645 / 65.360 | 71 |
| Excess color pixels | 78.020 / 78.014 | 65.450 / 66.166 | 72 |
| Connected color outline | 78.248 / 78.244 | 65.691 / 66.406 | 72 |

The replay refitted the review at seeds 42 and 7 using the existing learned inventory region, 360 healthy training photos and 60 validation photos. It preserved all existing warnings and reviewed empty predictions among 341 images. Only 050 and 081 changed. Ten damaged bags still had zero overlap per run. Simulations, histogram bins, margins and connectivity are engineered. These choices used feedback from benchmark failures. To run the cumulative comparison use `--inventory-strips` in the reproduction command.

## Checking partial contour agreement

The extra screw in damaged bag 065 went unreported because the detector could not first locate both expected screws. The longer one had matching contours at only two brightness thresholds. The original check required three.

The optional `--partial-pairs` review preserves existing warnings. It requires confident compact part locations and matching contours for both learned lengths at two or more distinct brightness thresholds. The earlier stage still requires three. The new review checks how much connected foreground the neural texture model finds outside the expected parts. It must exceed the maximum found by the same procedure on 360 training and 60 validation photos.

Initially two folds near the enclosure border passed as long parts in logical images 038 and 109 at seed 7. After trimming the masks, they overlapped zero and six true pixels respectively. We now require the midpoint of each expected part to be inside the region learned from normal compact part locations. This removed both errors. It may also exclude legitimate parts near the edge.

To reduce the extra area around the remaining warning, we average the image gradient in successive bands inside the mask. We trim to the first band that reaches half the maximum response. This rule is engineered and can remove true pixels. On 065 the first run lost 323 true pixels while removing 1,098 false pixels. The second lost 323 true pixels and removed 1,086 false pixels.

| Method | Structural Dice (%) | Mean per damaged bag (%) | Physical overlap |
|---|---:|---:|---:|
| Incoming | 78.248 / 78.244 | 65.691 / 66.406 | 72/82 |
| Two levels with midpoint check | 78.613 / 78.616 | 66.578 / 67.296 | 73/82 |
| Trim to boundary | 78.773 / 78.774 | 66.726 / 67.443 | 73/82 |

We recomputed healthy limits and replayed the review with the existing models, component detections and incoming counts for all 341 bags at seeds 42 and 7. Only 065 changed. The resulting structural totals, including healthy warnings, were 115,505 / 114,592 correct pixels out of 145,181 / 142,859 predictions and 148,078 annotated pixels. Giving perfect outlines to the nine remaining complete misses alone would yield 81.81 / 81.88% Dice. Improving partially correct masks remains necessary.

Use `--partial-pairs` in the reproduction command to run the full comparison. This result is retrospective and the new recovery rests on one example.

## Using nearby texture to recognize altered ends

Physical cases 026 and 035 had visible attachments with unusual surfaces. The earlier test looked for two exposed ends on a shortened part. Neither case triggered it. A flat patch at the end of a contour could also be light reflecting off the enclosure.

The optional `--shaft-context` review uses 332 well-aligned normal components. We shift each starting point inward to the expected join, reduce the contrast of the adjacent attachment and vary its brightness. This gives the classifier a known changed end. The negative examples include the original aligned components and 1,034 naturally short contour proposals in healthy training images. We calibrate on the short proposals and 156 more from healthy validation photos. A score must exceed both zero and the highest healthy candidate score. The review only examines empty predictions.

Both classifiers use a brightness histogram and brightness statistics of the end surface. The control zeros the shaft features. The full model also sees brightness, variation and texture along the shaft near each end, plus brightness to the sides. We extend the strongest qualifying end using the existing scale estimate. Crop dimensions, simulation ranges and rectangular mask proportions remain manually chosen. An alternative simulation using the brightness of sampled shaft pixels as a target produced healthy false alarms.

| Method | Structural Dice (%) | Mean per damaged bag (%) | Physical overlap |
|---|---:|---:|---:|
| Incoming | 78.773 / 78.774 | 66.726 / 67.443 | 73/82 |
| End alone | 79.210 / 79.215 | 67.765 / 68.481 | 74/82 |
| End and shaft | 79.646 / 79.654 | 68.759 / 69.476 | 75/82 |

The two-seed replay refitted the classifiers on normal photos and reviewed all 341 incoming decisions with previously learned lengths and counts. Only 026 and 035 changed. The end-only control recovered 026. The full model covered 1,145 of 1,416 true pixels on 026 and 1,136 of 1,545 on 035. Neither run added healthy or logical warnings. In a separate sensitivity check across seeds 0 through 8 and 42, both candidate scores cleared the cutoff each time. Some starts also scored regions in already flagged images above threshold. This check varied the new classifier only.

Seven damaged bags still had zero overlap in each run. They accounted for 4,565 / 4,682 missed pixels. Partly detected bags accounted for 25,727 / 26,523 missed pixels. Better outlines remain the larger opportunity. The advantage of including shaft features rests on one additional example on a benchmark used during development.

To run all stages from scratch, replace the reproduction flag above with `--shaft-context`.

## Choosing one end of a shortened part

When the detector sees a shortened shaft, marking both possible attachment sites can double the highlighted area. We reused the [free end classifier](SITE_FREE_ENDS.md) to check unmarked images and unresolved two-end predictions. We estimate the missing length by subtracting the observed length from the closest normal length after allowing for the expected attachment.

The learned ranker compares brightness profiles along the shaft. A second check asks which end still resembles a normal free tip. We aligned 332 healthy pairs and stored small grayscale views spanning each free tip and its immediate surroundings. We averaged squared differences to the eight closest examples. We set the cutoff at the 90th percentile of distances for 58 healthy validation tips. When only one end exceeds this cutoff, we mark that end. Otherwise we use the ranker.

| Decision | Structural Dice (%) | Mean per damaged bag (%) | Bags with overlap |
|---|---:|---:|---:|
| Incoming | 79.646 / 79.654 | 68.759 / 69.476 | 75/82 |
| Rank alone | 80.166 / 80.390 | 69.749 / 70.608 | 75/82 |
| Rank with free tip comparison | 81.108 / 81.342 | 70.679 / 71.538 | 76/82 |

The two-seed replay refitted the new stage on healthy photos and reviewed all 341 bags using saved-in-memory incoming counts. Both runs changed damaged bags 024, 030, 037 and 040. Seed 7 also changed 049. Both recovered 1,291 of 1,459 pixels on previously missed bag 030. On 040 the ranker alone chose the wrong side, while the tip comparison recovered 1,386 of 2,201 pixels. No logical or healthy predictions changed. Six damaged bags still had zero overlap in each run.

The apparent advantage over ranking alone rests on one example. This benchmark informed the engineering choices. The replay reconstructed ambiguous pairs from changed equal-area two-end decisions. The integrated route checks equality of both masks at the end-role stage, then uses unchanged area as a proxy for an unchanged mask. A later mask with identical area could be mistaken for the original. Other products retained their incoming counts. A fresh full run uses `--shaft-direction` in place of `--shaft-context`.

## Learning material outlines from simulated color changes

A rough warning can include the surrounding surface or miss a faint edge. We trained a small network to correct both errors. Every sixth healthy training image supplies a field of color differences from the existing normal appearance model. We added 1,200 simulated inserts with varying shapes, colors, opacity and edge blur. We distorted each known shape again to create an imperfect starting outline. The network learned to recover the original shape from 256 sampled pixels per example using distance to the rough boundary and local color statistics at four scales.

At inspection we keep connected regions that touch the original prediction and close small gaps. The model only reviews existing material predictions with unchanged area. Matching areas cannot guarantee identical masks. The two thresholds below compare a conventional probability cutoff with a lower cutoff that favors recall. We chose the latter after looking at development results, so the difference is retrospective.

| Decision | Structural Dice (%) | Mean per damaged bag (%) | Bags with overlap |
|---|---:|---:|---:|
| Incoming | 81.108 / 81.342 | 70.679 / 71.538 | 76/82 |
| Probability above 0.50 | 81.855 / 82.047 | 71.256 / 72.053 | 76/82 |
| Probability above 0.35 | 82.062 / 82.131 | 71.351 / 72.126 | 76/82 |

The two-seed replay refitted the outline network on normal data using the existing color models and incoming predictions. Repeating the fit returned identical counts for all 341 bags at each seed. Seven of eight changed masks improved in both runs. On thin object 064, Dice rose from 64.1 / 62.9% to 83.1 / 77.8%. On reflective object 062 it fell from 84.3 / 84.3% to 83.3 / 82.0%. The six completely missed damaged bags remained missed. Healthy and logical predictions stayed unchanged. The other four products retained their previous counts. To run the integrated pipeline from scratch use `--chroma-outline` instead of `--shaft-direction`.

## Distinguishing stains from reflections

A reflection can look colorful even on healthy metal. We counted how often each color channel was brightest inside the inventory region. Green won least often on normal bags. To avoid a few very bright pixels dominating a patch, we capped this channel's lead over the other two at its healthy 99.8th percentile (14 levels). A seven-pixel square must exceed the strongest average in normal training and validation (12.408 levels). Channel selection and limits come from healthy images. The patch size and percentile were engineering decisions informed by this benchmark.

Three small networks each trained on 1,200 normal crops with simulated color shifts of different hues and intensities. They use brightness, color differences and texture at three scales. We retain connected positive regions that intersect strong color evidence. For small regions we also compare a more permissive boundary within a quarter of the learned component scale.

| Method | Structural Dice (%) | Mean per damaged bag (%) | Bags with overlap |
|---|---:|---:|---:|
| Incoming | 82.062 / 82.131 | 71.351 / 72.126 | 76 / 76 |
| Neural core | 82.628 / 82.397 | 72.211 / 73.218 | 76 / 77 |
| With nearby context | 82.756 / 82.495 | 72.698 / 73.587 | 76 / 77 |

We refitted the new stage for seeds 42 and 7 and replayed all 341 bags against existing decisions. Four damaged bags improved (048, 049, 052, 053). Three regressed (050, 056, 073). On 049, removing a second incorrect warning raised Dice from 36.0 / 50.2% to 75.7 / 78.1%. On 052 the second run recovered 318 of 321 pixels but included 250 extra pixels. Healthy and logical warnings stayed unchanged. Earlier product counts were retained for the other four categories. These are development results. Use `--tint-context` in place of `--chroma-outline` for the integrated run.

## Checking a repeating surface

A damaged thread can still look metallic. We aligned the two recurring lengths in 306 training and 50 validation photos where both contours could be located. We oriented the strips from the dimmer end. The median difference between healthy strips and shifted copies was smallest at a shift of four samples among shifts from one to ten. We used that spacing to measure how much the pattern changes along each part.

The check only reviews empty decisions. The mean difference must exceed the maximum on healthy examples (15.41). If even the lower quarter of differences exceeds its healthy maximum (9.68), we mark the sampled span. An isolated interruption can instead indicate that two separate objects were grouped into a single long part. If the longer strip contains a window darker than the first percentile of normal examples, we check for distinct anchors and project the length difference from both possible short parts.

| Screw bag metric | Incoming | Sustained error only | Including interrupted span |
|---|---:|---:|---:|
| Logical Dice (%) | 94.846 / 91.903 | 94.846 / 91.903 | 94.846 / 91.916 |
| Structural Dice (%) | 82.756 / 82.495 | 82.952 / 82.692 | 82.952 / 82.692 |
| Mean structural Dice per damaged photo (%) | 72.698 / 73.587 | 73.570 / 74.459 | 73.570 / 74.459 |
| Combined Dice (%) | 94.600 / 91.714 | 94.603 / 91.717 | 94.603 / 91.730 |

We fitted the new stage on healthy photos and replayed all 341 bags at seeds 42 and 7. Both recovered 867 of 1,018 annotated pixels on damaged bag 034, with 541 extra pixels. Only seed 7 needed the length correction on logical bag 024, recovering 2,162 of 2,598 annotated pixels. Healthy alarms stayed at one and zero. Five and four damaged bags respectively had no overlap.

Each decision rests on one previously missed example. The comparison uses the familiar development set. The period is learned, while the sampling geometry, decision rules and rectangular projections are engineered. A neural model trained on synthetic partial erasures also fired on healthy examples and was excluded. The four other products retained their previous counts. Use `--repeat-gap` instead of `--tint-context` for the integrated run.

## Learning how a ring bends

A gap detector can miss metal that bends away from the original rim. We unrolled intact circular parts from normal training photos into strips. Each column represents one angle and each row represents a distance from the center. We simulated gaps and independently shifted the two sides inward or outward. A circular convolutional network learned three outputs per angle, covering missing material and the two directions of movement.

For reliable centers we calibrated total movement against the 99.95th percentile of training and validation scores and required supporting evidence from the original gap detector. The local rule marks the affected arc. When both sides of a gap move outward, the alternative marks the whole distorted rim plus nearby displaced material. The projection rules and cutoffs are engineered and were developed with feedback from these examples.

| Screw bag metric | Incoming | Local arc | Including both sides |
|---|---:|---:|---:|
| Structural Dice (%) | 82.952 / 82.692 | 83.322 / 83.104 | 83.441 / 83.248 |
| Mean per damaged photo (%) | 73.570 / 74.459 | 75.550 / 75.624 | 75.710 / 75.819 |
| Damaged photos with overlap | 77 / 78 | 78 / 78 | 78 / 78 |

We refitted the network for seeds 42 and 7 and replayed all 341 bags with existing inventory evidence. Both runs improved structural cases 016, 018, 033 and 039. The first run recovered 171 of 204 annotated pixels on previously missed case 033. Only case 039 benefited from marking the whole rim. The resulting masks covered 1,294 / 1,301 of 1,397 annotated pixels with 404 / 370 extra pixels. Healthy and logical predictions stayed unchanged. Earlier counts were retained for the other four products. Use `--bent-rim` instead of `--repeat-gap` for the integrated run.

## Following rough edges near openings

The exterior detector often finds the dark opening and misses its frayed edge. We trained a small network on healthy images to predict two measures of fine detail from brightness, color spread, broader contrast and edge direction. We compared extending each opening along any strong texture with requiring more detail than the network expects. Normal validation images set the brightness and texture limits. We restrict growth to nearby connected regions and avoid bright reflections.

| Screw bag metric | Incoming | Fine detail alone | Unexpected detail |
|---|---:|---:|---:|
| Structural Dice (%) | 83.441 / 83.248 | 83.213 / 83.061 | 83.939 / 83.719 |
| Mean per damaged photo (%) | 75.710 / 75.819 | 75.613 / 75.797 | 76.233 / 76.357 |
| Combined Dice (%) | 94.611 / 91.740 | 94.599 / 91.731 | 94.619 / 91.748 |

For seeds 42 and 7 we fitted the exterior and texture models on normal photos and replayed all 341 bags with earlier counts. Nine of thirteen changed masks improved in both runs. Four regressed (005, 006, 008 and 010). On 003 the first run covered 2,398 of 2,669 annotated pixels, up from 1,718. No logical or healthy warnings changed. Both runs still missed four damaged bags. Matching area is a proxy for an unchanged incoming mask. The percentile choices and growth rules were developed on this benchmark.

The fresh integrated screw bag run reproduced seed 42 through `--tint-context` before termination. The separate seed 7 run restricted the final evaluation loop to that seed and reproduced 91.916 / 82.692 / 91.730% logical, structural and combined Dice through `--repeat-gap`. These checks predate the rim and texture additions. The current replay retains previous counts for the other four products. Use `--opening-texture` instead of `--bent-rim` for the integrated run.
