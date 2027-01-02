# Which part of a replacement would actually change?

The [second family detector](SHARED_PATCH_FAMILY.md) could recognize two parts of the same size where it expected one of each. It highlighted both complete parts. If two short parts are present and one should be longer, the missing section can lie beyond both outlines.

**Changing the outline alone raised mean logical Dice per bag from 41.471 / 41.673% to 48.452 / 47.895%.** The first run gained seven logical hits and the second gained six. This comparison uses the previous material and size conflict alarms. Each pair throughout shows seeds 42 and 7 on the same photos.

## What was going wrong?

In the earlier joint size conflict experiment, the warning for a size conflict without a material alarm covered 97,065 / 86,785 pixels across logically defective photos. Only 17,501 / 15,960 of those pixels overlapped the actual defects. A second problem affected much larger warnings. In both runs, 14 logically defective photos received a whole-enclosure warning for low material. Eight had more than 100,000 annotated defect pixels. The other six had small defects, so even a correct hit could give poor overlap. This size split is an audit of predictions and never enters the model.

We tested two changes independently. The first changes the shape of the warning. The second changes how the detector decides that a part is absent.

## Replacement outlines

For each size discovered from healthy images, find the column with the strongest mean signal in its aligned template. The method assumes this column is a common landmark. For the two recurring sizes it lies near one end. Estimate the distance from that column to the far edge using the learned size and the template center.

For a size conflict, compare the distance for the matched template with the distance for the underrepresented size. Highlight only the interval between those endpoints in the candidate's orientation. When either of two parts could be the replacement, show both possible intervals. The strip width comes from the template height. Keep the whole candidates for surplus material or when there is no replacement interval. Previously nonempty compact predictions are unchanged.

## Is a part missing?

The detector first covers compact items. It then uses the earlier estimate of total remaining material. We compared five alternatives with that baseline.

* **Template** uses the median aligned landmark across sizes. Search 36 orientations and combine the last expected peak with total material. Standardize both measurements on the 96 training images before adding them.
* **Neural** replaces template correlation with a small convolutional network. The strongest template matches in healthy training photos supply provisional landmark locations. Train with nearby positive crops, distant negatives and quarter turns. Low combined scores suggest that an expected landmark is missing.
* **Remaining** covers the strongest matches except the last expected one. Measure how much brightness change and texture remain at several distances from the enclosure boundary. Learn a nonnegative weighted average that varies little across healthy training photos. Add this normalized estimate to the earlier material estimate.
* **Verified** accepts the neural shortage warning only when too few candidates have more than 50% probability of being a part.
* **Joint** adds standardized measurements of total material, remaining material and neural landmark strength.

Each score cutoff uses the smallest value observed across healthy training and validation photos. Surplus and substitution checks stay fixed. All versions use manually designed rules for interpreting the measurements.

## Results on screw bags

Only screw bags passed the existing count checks across the five products. Each run evaluated 137 logical defects, 82 physical defects and 122 healthy bags. All configurations flagged three healthy bags per run. A hit means at least one correct pixel.

| Shortage check and outline | Pooled logical Dice | Logical hits | Mean logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|---:|---:|
| Material, whole candidates | 80.967 / 81.063% | 86 / 85 | 41.471 / 41.673% | 1.304 / 1.019% | 76.151 / 76.978% |
| Material, replacement interval | 81.527 / 81.578% | 93 / 91 | 48.452 / 47.895% | 1.314 / 1.030% | 76.661 / 77.458% |
| Template, replacement interval | 80.205 / 80.273% | 91 / 89 | 47.074 / 46.830% | 1.314 / 1.030% | 75.279 / 75.593% |
| Neural, replacement interval | 84.396 / 83.443% | 94 / 91 | 49.816 / 48.574% | 1.323 / 1.118% | 77.954 / 77.752% |
| Remaining, replacement interval | 85.460 / 85.522% | 88 / 85 | 48.108 / 47.313% | 1.404 / 1.180% | 79.202 / 80.080% |
| Verified, replacement interval | 82.946 / 82.750% | 91 / 86 | 48.256 / 46.733% | 1.234 / 1.118% | 77.042 / 76.769% |
| Joint, replacement interval | 85.036 / 84.058% | 93 / 89 | 49.618 / 48.133% | 1.404 / 1.180% | 79.109 / 78.921% |

The neural landmark gave the highest average logical overlap per defective photo. The remaining-material method gave the highest pooled logical and combined Dice. Only its second run exceeded 80% combined Dice. It still marked just 9 / 7 of 82 damaged bags. The remaining-material shortage rule fired on one damaged photo per run, compared with two for the neural method. Assessing damage separately from absence remains important. These comparisons used familiar development data. They do not establish blind generalization or change the [main inspector](FIVE_PRODUCT_PROGRESS.md#shared-inspector-results).

## Reproduction

The [report](shared_patch_anchor_results.txt) lists product, seed, shortage check, outline, pooled logical Dice, logical hits, pooled structural Dice, physical hits, pooled combined Dice, healthy alarms and mean logical Dice per defective photo. Dice is in percent. Inactive rows skipped this stage. The material and whole-candidate rows reproduce the earlier joint `amount_mix` results.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=65536
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
.artifacts/vision/bin/python -B -m normal_parts.shared_patch_anchor "${roots[@]}" |
    diff -u shared_patch_anchor_results.txt -
.artifacts/vision/bin/python -B -m unittest tests.test_shared_patch_anchor tests.test_shared_patch_family
```
