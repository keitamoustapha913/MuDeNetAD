# When damage looks like a missing component

In the [learned inventory experiment](EXTENT_MASS.md), eight physical defects triggered broad warnings in the round-part check at both seeds. Each warning marked 127,145 pixels. Together they accounted for 1,017,160 of the 1,043,509 predicted pixels on physically damaged bags at seed 42. The detector often found a fragment, lost confidence in the object's identity and then marked nearly the entire region where an absent object could have been.

## Recognizing fragments

A small convolutional network predicts a separate heat map for each of the two inferred compact part types. Its supervision comes from the strongest recurring centers and the [learned split](PEAK_SET.md) on normal training photos. We trained it twice at each seed, with and without a random section of one part hidden. The controls start from identical weights and draw the same random numbers. We compared the weakest retained center with the highest spare score seen on 60 normal validation photos. A complete inventory requires the expected count of each type and no additional strong candidate.

We initially tried clearing any warning on a bag with a complete compact inventory. That incorrectly cleared valid long-part warnings and missed at least 87 logical defects per run. The revised check can only reconsider a warning raised by the compact inventory. A separate missing long-part alarm takes precedence.

A second network reads radial brightness profiles around the predicted centers. We hid sectors of normal profiles and trained a circular convolution to find the hidden angles. On a confirmed complete inventory we tested clearing the warning, marking the predicted sector, marking the entire suspect part and keeping the earlier warning when the sector evidence was weak.

## What did the control show?

Using the maximum spare score, the network trained with hidden sections correctly recovered the expected counts on 57 and 59 of 60 validation photos. Training on intact parts reached 60 and 59. With the earlier material check and the sector mask, training on intact parts reduced the number of broad warnings on physical defects from eight and ten to one and two. Hiding sections left three and five. Both variants still confuse some unusual parts with healthy ones.

The learned type split, heat maps and angular classifier use normal photographs. The decision to revisit these cases came from looking at benchmark failures. This remains a retrospective experiment on bags, conditional on the earlier discovery of a stable compact inventory and paired lengths. The primary five-product detector is unchanged.

## Checking the long-part decision separately

Two additional networks estimated the visible amount of elongated material. We paired seed 42 with 13 and seed 7 with 31. For each pair we averaged the two scores on each image and recalibrated the minimum on the same good validation images. A low amount and a weak second center must agree before the broad inventory warning takes precedence. No test annotation enters this decision.

For the comparison below we use the intact training control. When the round inventory is complete and the angular network exceeds its highest normal validation score, we mark the whole suspect component. Otherwise we clear only the round warning. All measurements include 122 good bags, 137 logical defects and 82 physical defects as appropriate. Dice values are percentages.

| Approach | Pooled logical | Pooled structural | Pooled combined | Healthy alarms |
|---|---:|---:|---:|---:|
| Previous inventory | 81.61 / 80.82 | 2.73 / 2.31 | 75.05 / 73.12 | 7 / 11 |
| Review compact components | 82.41 / 82.41 | 4.50 / 4.05 | 80.64 / 79.85 | 6 / 9 |
| Also average material estimates | 83.53 / 83.50 | 4.50 / 7.19 | 81.79 / 82.45 | 6 / 9 |

The averaged results pass two pooled targets on bags. Broad warnings on damaged bags fell to one and zero. We still missed seven logical defects per run and 70 and 69 physical defects. Mean logical Dice was 65.33% and 65.44%. Mean structural Dice was 5.11% and 6.70%. The combined pooled gains largely reflect the large area of missing-inventory annotations and removal of costly overpredictions. This is a poor standalone damage detector. A threshold of three median absolute deviations below the median instead of the observed minimum brought combined Dice down to 79.59% in the second run. The two runs share photographs and earlier experimental decisions.

## Reproduction

The first command includes the rejected bag-wide clearing experiment for comparison. The following commands limit corrections to their source and replay the per-photo pixel counts. They use the saved results from the earlier inventory stages.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m normal_parts.partial_parts_check "$BAG"
python -m normal_parts.partial_arc_check "$BAG"
python -m normal_parts.material_repeat "$BAG"
python -m normal_parts.partial_joint
python -m unittest tests.test_partial_parts
```
