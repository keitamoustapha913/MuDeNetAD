# Learning how to recognize a complete part

The [earlier pair check](POSE_PAIR.md) assumes a long part contains an uninterrupted bright line. That decision breaks down when the part is darker than its surroundings. We tested whether a neural network could learn what counts as a complete line from healthy examples.

## Training without defect labels

The existing pose detector supplied two likely parts and provisional length classes. For each seed, 118 of 120 sampled normal training photos had one candidate of each length. These gave 236 provisional labels. The candidates are weak training labels and can be wrong.

For each part the [network](normal_parts/pose_trace.py) examines 495 possible axes. It reads 60 grayscale samples per axis in groups of five. A shared network with 16 hidden units scores each group. A smooth minimum combines the group scores so that several weak sections can contribute to learning. The strongest axis supplies the part score. The loss asks the network to distinguish the two provisional length classes. Training randomly samples 64 axes per part at each step. Evaluation uses all axes.

The highest part score represents evidence of a complete long component. We set the lower limit to the minimum observed on eligible training and validation photos. Both pose models must report a shortfall before the earlier orientation network draws the disputed extensions. An existing prediction always takes priority. The learned check replaces the brightness decision in this experiment. It does not run as an additional vote alongside it.

## Why train twice per seed?

One initialization learned to favor dark lines in these bright parts. We repeat training with the initial output weights and bias negated, keeping inputs, sampling and the rest of the network fixed. For each seed we select the smaller training loss on the provisional labels before evaluating test cases. The accuracy figures measure agreement with training labels, not performance on unseen images.

| Seed | Initial loss | Reversed loss | Initial accuracy | Reversed accuracy | Selected start |
|---|---:|---:|---:|---:|---|
| 42 | 0.169 | 0.630 | 94.07% | 59.32% | Initial |
| 7 | 0.632 | 0.190 | 61.02% | 92.80% | Reversed |

Using only the initial starts for both seeds, or only the reversed starts, recovered none of the missed logical bags after agreement. Selecting by training loss recovered 036 and 038 for both outlines and 096 at seed 42. The previous mask on 096 at seed 7 was preserved.

## Reversing the contrast

We inverted each sampled intensity with `255 - intensity` before training, calibration and scoring. The upstream poses, provisional labels and outline images stayed fixed. This tests the length decision in isolation. It says nothing about whether component discovery can handle a fully inverted image.

The preferred starts exchanged places. Seed 42 selected the reversed start with 94.07% training accuracy and seed 7 selected the initial start with 92.80%. Only one individual network vote changed, on structural bag 042. The joint decisions were unchanged. In a separate check, applying the old five-point brightness average to the inverted samples and recalibrating its minimum yielded limits of 108.0 / 110.8. The inverted scores for 036, 038 and 096 all exceeded those limits. That rule missed all three.

## What changed in the final predictions?

| Decision with both networks voting | Logical bags located by this stage alone | Logical bags located after earlier stages | Healthy alarms after earlier stages |
|---|---:|---:|---:|
| Fixed brightness | 37 | 135 / 134 | 0 / 0 |
| Initial starts | 0 | 132 / 132 | 0 / 0 |
| Reversed starts | 0 | 132 / 132 | 0 / 0 |
| Lower training loss | 33 | 135 / 134 | 0 / 0 |
| Lower training loss after contrast reversal | 33 | 135 / 134 | 0 / 0 |

Used alone, the learned version lost overlap on logical bags 022, 023, 089 and 093. All had earlier predictions. The learned and fixed versions produced identical predicted area and overlap per photo in the cumulative replay. Across 1,568 photos, pooled logical Dice stayed at 91.73 / 91.27%, structural Dice at 87.16 / 87.19% and combined Dice at 91.29 / 90.88%. All 15 pooled thresholds passed.

This result removes one fixed brightness decision while preserving the benchmark measurements. The candidate search, local grouping, score aggregation, two-length assumption and outline geometry remain engineered. Only screw bags qualified. The two outlines share an alarm decision. Test failures influenced the investigation, so the comparison remains retrospective.

## Verification and reproduction

A fresh fit of the pose and length models reproduced the [ordinary score archive](normal_parts_pose_trace_results.json) byte for byte. The [inverted experiment](normal_parts_pose_trace_inverted.json) reused the candidate poses and refitted the local networks. The [recount](normal_parts/pose_trace_results.py) checks pose availability, alarm decisions and shared outline counts against the brightness experiment. Earlier stages use saved counts. The optional live predictor is `normal_parts.pose_trace.inspector(root, seed)`, in place of the earlier pair inspector.

```bash
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m normal_parts.pose_trace "${roots[@]}" | cmp - normal_parts_pose_trace_results.json
python -B -m normal_parts.pose_trace --invert "${roots[@]}" | cmp - normal_parts_pose_trace_inverted.json
python -B -m normal_parts.pose_trace_results "${roots[@]}"
python -B -m unittest tests.test_pose_trace tests.test_pose_pair tests.test_pose_shortfall tests.test_pose_inventory tests.test_edge_embedding tests.test_edge_reference
```
