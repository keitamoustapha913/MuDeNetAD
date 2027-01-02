# Detecting an internal split

The [extra object experiment](SHARED_PAIR_SELECTION.md) recovered the two largest missed extra ends. An 8,628-pixel defect still went unmarked. Although both sections were present, a gap separated them. Counting sections and averaging the color across each section hid this narrow interruption.

## How to teach the model about gaps

We repeat the healthy pair search on all five collections. Only connectors qualify. We align the two largest texture regions separately using each region's strongly colored interior. We measure the range of color channels along a narrow strip through the center. A profile starts and ends at strong color observations, preserving dips in between.

The [learned repeat interval](SHARED_PART_ROWS.md) sets the window length. Both runs found 15 pixels. We sampled 4,096 healthy training windows, copied each one and weakened an internal segment of one to seven samples by 40–100%. The original windows and their modified copies train the network. The artificial gaps are changes to measurements, not rendered images.

We compared four checks.

- **Minimum signal** measures the weakest color within a window.
- **Shuffled split** trains a classifier after randomly reordering its binary targets.
- **Neural split** learns whether a window has a gap from the raw signal.
- **Relative split** divides each window by its maximum and trains a network to mark individual modified samples. It highlights one repeat interval around the strongest response. If the measured length exceeds the closest multiple of the repeat interval by more than any healthy example, it marks the whole region.

The first three checks highlight the whole suspect region. Each method uses its own maximum healthy score across training and validation. We keep all previous warnings and require a single suspect region. The color thresholds, profile alignment, simulation, limits and mask choices are engineered. Test misses guided the design. This standalone study leaves the main inspector unchanged.

## What did the simulation establish?

Each training seed provided 192 training and 120 validation profiles. From the latter we generated 4,096 modified windows, using a separate random draw. Numbers count modified windows above each method's healthy maximum. These are repeated measurements from 60 healthy validation photos also used to set thresholds.

| Check | Seed 42 | Seed 7 |
|---|---:|---:|
| Minimum signal | 2,433 | 3,980 |
| Shuffled split | 523 | 1,651 |
| Neural split | 1,955 | 2,538 |
| Relative split | 1,924 | 4,030 |

Performance varied with the extracted profiles and threshold. The relative model produced three additional healthy alarms in the second run. After inspecting this effect, we checked the profile length independently. We subtract the closest integer multiple of the learned spacing from the observed length, then compare this excess with the largest healthy excess. The combined check requires both the length test and relative split model to identify the same single part. We compare this with the length check alone.

## Results on real connector photos

Each pair lists seeds 42 and 7. A hit requires one correctly highlighted pixel.

| Check | Structural Dice | Physical hits of 85 | Mean structural Dice per damaged photo | Healthy alarms of 119 |
|---|---:|---:|---:|---:|
| Previous | 80.096 / 77.985% | 43 / 44 | 38.094 / 37.223% | 0 / 2 |
| Minimum signal | 81.948 / 78.184% | 44 / 45 | 39.157 / 38.301% | 0 / 3 |
| Shuffled split | 81.948 / 74.940% | 44 / 47 | 39.157 / 38.426% | 0 / 2 |
| Neural split | 79.047 / 74.703% | 44 / 46 | 39.157 / 38.345% | 1 / 3 |
| Relative split | 81.948 / 77.606% | 44 / 47 | 39.157 / 38.715% | 0 / 5 |
| Length alone | 81.948 / 79.898% | 44 / 45 | 39.157 / 38.301% | 0 / 2 |
| Length and relative split | 81.948 / 79.898% | 44 / 45 | 39.157 / 38.301% | 0 / 2 |

The maximum healthy length excess was two pixels in both runs. The length check alone matched the combined result, so this study does not demonstrate a neural advantage. Both recovered one physical miss per run without a new healthy alarm. Logical hits stayed at 106 of 108 and logical Dice stayed at 91.391 / 91.402%. Combined Dice rose to 90.910 / 90.837%.

One large defect accounts for the improvement. The combined check still missed 41 / 40 damaged products and fell short of 85% structural Dice. A blind evaluation with more examples of split parts would be necessary to establish the value of the second signal.

## Reproduction

The [saved report](shared_part_split_results.txt) follows the [earlier conventions](SHARED_PAIR_SELECTION.md#reproduction). Split rows give training and validation profile counts, healthy limit, detected synthetic gaps and number tested. Changed rows compare with the earlier method that filled empty predictions. The four collections where the healthy pair search did not activate retain their archived scores.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B -m normal_parts.shared_part_split_report \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_part_split_results.txt -
```
