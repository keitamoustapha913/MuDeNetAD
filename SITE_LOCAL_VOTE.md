# Does one damaged item mean the whole assortment is wrong?

On breakfast box 013 the incoming detector highlighted about 91,000 pixels for a defect covering 6,417 pixels. A strip on one fruit changed its appearance enough to confuse the assortment classifier. The same issue can arise from natural variation. In the second run it marked an entire compartment on two healthy boxes.

## Learning to recognize an item from patches

The detector already finds recurring objects and estimates the expected count of each of two appearance groups from normal images. We rank those objects by the existing classifier's score and assign the expected number to each group. This supplies approximate labels for training without fruit names, coordinates or damage annotations.

For each object we sample 149 patches within seven eighths of its learned radius. A small network learns to predict the object's group from each patch's color and texture at two scales. We average the raw network scores over the patches to decide the object's identity. We require correct assortment counts on at least 95% of healthy validation photos. Both runs passed on all 62 boxes.

Only warnings covering the same area as the learned compartment and with the expected number of detected objects qualify. Equal area is a proxy for the original warning. If the patch votes still indicate an invalid assortment we keep that warning. Otherwise we compare patches against a memory of normal patches of the predicted type. The object with the highest average of its five largest squared distances supplies the outline. If its score falls below or equals the 95th percentile of validation object scores, we clear the warning. Otherwise we smooth its distance map and retain pixels above 35% of the peak.

## Breakfast box replay

Pairs show seeds 42 and 7. Both Dice columns are percentages. All alternatives use the same neural identity votes.

| Method | Pooled structural Dice | Mean Dice per damaged box | Healthy alarms |
|---|---:|---:|---:|
| Incoming | 78.034 / 72.886 | 37.442 / 36.756 | 0 / 2 |
| Mark a whole item | 82.116 / 80.517 | 38.216 / 37.356 | 0 / 2 |
| Compare to either type with calibration | 82.349 / 81.561 | 38.128 / 37.865 | 0 / 0 |
| Compare to predicted type without calibration | 82.377 / 81.380 | 38.247 / 38.055 | 0 / 2 |
| Compare to predicted type with calibration | 82.377 / 81.600 | 38.247 / 38.055 | 0 / 0 |

Most of the gain comes from reconsidering whole-compartment warnings. Group-specific memory adds a small improvement. On 013, the final outlines marked 2,179 and 2,288 pixels, including 1,802 and 1,892 correct pixels. This improves Dice but misses much of the actual strip. The second run's score on damaged box 054 barely cleared the calibration limit, so its recovery is sensitive to that threshold.

Only two and four photos changed. Removing any one box left a pooled structural gain of at least 2.12 and 6.62 percentage points respectively. No logically defective photo changed. The second run's logical Dice increased because it cleared two healthy alarms. Complete structural misses stayed at 39 and 38 of 90. Other products had no qualifying regional assortment model.

## Reproduction and limits

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_set_route "${roots[@]}" --local-vote
python -m unittest discover -s tests -p test_site_local_vote.py
```

Reusing the upstream models and predictions, we reloaded the photos, redetected landmarks and retrained the patch network. All five comparisons reproduced the exploratory counts and passed checks of class, annotation area and overlap bounds across 1,568 photos per seed. The two runs share test photos. Benchmark errors informed the thresholds and the choice of features. Generalization remains untested.
