# Finding a blocked opening when a part is hard to recognize

Two of the nine screw bags that received no warning in either [earlier run](LOCAL_BREAK.md) had material inside an opening. Finding the component first can fail when its center looks unusual. We trained a small network to scan the entire photo for these changes.

## How we made practice examples

We estimated a brightness threshold from good photos, extracted enclosed dark regions and looked for a range of sizes that recurred across photos. We favored larger openings among similarly frequent candidates. This supplied 596 examples with a median area of 267 pixels at the training resolution. These are automatically estimated regions and may include unrelated shadows.

We filled an opening with a patch of nearby material or a patch from another good image. We varied its brightness, position and orientation. The original opening supplies the target mask. The network also saw intact openings and random clean crops. In the hard negative experiment we repeatedly found places in good training photos that received high scores and included those locations as clean examples.

We calibrated the strongest network response using 60 good validation photos. A second check measured average brightness, brightness variation and fine detail in the interior of each proposed region. We required at least two of these measurements to exceed their respective maxima inside the normal training openings. The new warning can only appear when earlier checks are silent. All comparisons use the existing benchmark.

## What changed in the stage comparison?

| Training and filtering | Complete misses at 42 | Complete misses at 7 | Good bags flagged at 42 / 7 |
|---|---:|---:|---:|
| Previous pipeline | 19 | 14 | 5 / 6 |
| Random clean crops | 19 | 13 | 5 / 7 |
| Include difficult clean crops | 17 | 12 | 6 / 7 |
| Also require unusual interior evidence | 17 | 12 | 5 / 6 |

Training on difficult clean crops recovered both damaged bags 071 and 074 at both starts. Both also flagged good bag 087. The interior check removed that warning. Brightness alone retained it. The two main runs covered 364 and 361 of the 364 marked pixels on bag 071 and 470 of 471 on bag 074. They also included some surrounding pixels.

We retrained the new stage at starts 13 and 31 and replayed each on both earlier inspectors. Neither recovered either defect. The interior check removed the additional false warnings from these two fits. These are four training starts on the same photographs. We cannot yet claim that the gain is reliable on new starts or products.

A separate size selection rule included the median number of openings per image when ranking recurring sizes. It supplied 1,266 examples. With difficult clean crops and the validation peak limit, it recovered two defects at start 42 and one at start 7. Both flagged good bag 087.

## Reproduction

Use the screw-bag dataset as ROOT. Use separate existing directories for each experiment. Repeat the first three commands for starts 42 and 7, and the fourth for 42, 7, 13 and 31. The reports are grouped by seed in the plain, hard, repeated and evidence archives.

```sh
python -m normal_parts.opening_scan SEED ROOT PLAIN
python -m normal_parts.opening_scan SEED ROOT HARD --mine
python -m normal_parts.opening_scan SEED ROOT REPEATED --mine --repeated
python -m normal_parts.opening_evidence SEED ROOT EVIDENCE
python -m normal_parts.opening_results
python -m unittest tests.test_opening_scan
```

## Does checking texture before setting the alarm limit help?

We set a new peak limit using only regions that passed the interior check. We tried good training and validation photos separately. We also tested restricting the warning area to the range of opening sizes seen during training. We applied all four variants to both saved inventory runs.

With the validation limit and no size restriction, start 31 recovered both defects but added false alarms on good bags 071 and 118. Start 13 recovered only defect 071 and added three false alarms. Start 7 raised 10 or 11 new alarms on good bags, depending on the earlier inspector. Its new warnings on damaged bags 017 and 033 missed the damage entirely. The training limit recovered one defect at start 13 and neither at 31. The size restriction excluded both desired warnings at every start. We kept the original calibration.

Run the first command for each of 42, 7, 13 and 31. Group the four reports by start in `normal_parts_opening_conditional.json.xz` before running the comparison.

```sh
python -m normal_parts.opening_calibration SEED ROOT CONDITIONAL
python -m normal_parts.opening_calibration_results
```

## Full detector verification

We retrained the complete inspector at starts 42 and 7. All 682 evaluations matched the expected counts for marked, predicted and correctly highlighted pixels. Only damaged bags 071 and 074 changed in each run. Both had previously received no warning.

| Start | Structural Dice | Mean Dice per damaged photo | Complete misses | Good bags flagged |
|---|---:|---:|---:|---:|
| 42 | 72.21% → 72.50% | 58.51% → 60.52% | 19 → 17 | 5 of 122 |
| 7 | 75.42% → 75.69% | 63.95% → 66.02% | 14 → 12 | 6 of 122 |

The estimated intervals for the change in pooled structural Dice include zero at both starts. Two recovered photos provide limited evidence. Logical predictions stayed unchanged. The [five-product comparison](FIVE_PRODUCT_PROGRESS.md) reuses the previously verified results for the other four products.

Run the first command for each start. Group the two compressed reports by start in `normal_parts_opening_live.json.xz` for the second command.

```sh
python -m normal_parts.repeated_inspector_check SEED ROOT OUTPUT --opening
python -m normal_parts.opening_progress
```
