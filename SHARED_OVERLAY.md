# Finding a transparent strip on a familiar surface

The [previous detector](SHARED_PATCH_COMPLETION.md) left breakfast box 013 completely blank in both runs. A strip crosses a piece of fruit, but the original color and texture remain visible underneath. A detector trained to find cuts can see perfectly ordinary texture there.

## What the networks learn

1. Find recurring items in healthy images. Only breakfast boxes qualified for this check among the five products. The detector receives no product name or hand-drawn item coordinates.
2. Take 288 crops from 96 healthy photos. Lay simulated translucent strips at random angles and positions. Vary opacity, blur, color and edge shading. This gives us the affected pixels for free.
3. Train a small convolutional network for 650 batches of 12 edits. Average its responses across four rotations. This produces a 40 by 40 map of evidence on each item.
4. A single bright patch can also be a reflection near the edge. Teach three small classifiers to recognize the wider pattern. They see the positive part of each map averaged down to 10 by 10 cells. Their training examples are 474 clean crops and 186 simulated overlays made from the healthy validation crops. The three classifiers start from different random weights and vote by averaging their scores.
5. Require a stronger vote than on any clean training or validation crop. Trace the connected region at the strongest local response. Choose the outline cutoff that maximizes average Dice on the 186 simulated overlays from seven candidates ranging from −2 to 4. The two runs chose 0 and 2. These validation crops participate in fitting, so they cannot measure generalization.

The overlay detector runs only when the earlier inspector returns an empty mask. Two controls help separate the decisions. The peak control uses the strongest local response averaged over a 5 by 5 window, with a threshold set by clean crops. The fixed control uses the learned vote with an outline cutoff of zero.

## What changed on real photos?

Each pair shows seeds 42 and 7. Both use the same test photographs.

| Method | Damaged boxes reached out of 90 | Healthy alarms out of 102 | Mean structural Dice per damaged box | Pooled structural Dice |
|---|---:|---:|---:|---:|
| Previous | 78 / 73 | 1 / 3 | 64.820 / 60.703% | 88.556 / 88.085% |
| Local peak | 79 / 74 | 2 / 5 | 65.840 / 61.754% | 88.628 / 88.145% |
| Learned vote, fixed outline | 79 / 74 | 1 / 3 | 65.840 / 61.479% | 88.761 / 88.163% |
| Learned vote, calibrated outline | 79 / 74 | 1 / 3 | 65.840 / 61.754% | 88.761 / 88.301% |

**Only photo 013 changed with the calibrated vote.** Its defect covers 6,417 pixels. The two masks covered 5,822 and 5,979 correct pixels out of 6,276 and 6,228 predicted. That gives 91.74% and 94.57% Dice. The simpler peak rule also found this strip, but raised one and two extra alarms on good boxes. The learned vote removed those extra alarms. No logical prediction changed.

## What did the simulation reveal?

We reserved 763 crops from 255 other healthy photos for this check. Each crop was tested clean and with one new simulated strip. Every missed edit contributes zero to mean Dice.

| Method | Clean alarms | Edited crops reached | Mean Dice |
|---|---:|---:|---:|
| Local peak | 6 / 8 | 488 / 582 | 59.057 / 69.294% |
| Learned vote, fixed outline | 2 / 3 | 553 / 442 | 66.214 / 48.373% |
| Learned vote, calibrated outline | 2 / 3 | 553 / 441 | 66.214 / 53.624% |

The learned vote reduced false alarms in both runs. **In the second run it reached 141 fewer edits than the peak method.** This sensitivity to training is a reason to keep both controls. The synthetic and real results answer different questions. One recovered real photo cannot establish reliable performance on transparent defects.

We chose the simulation and explored several ways of presenting the maps to the reviewers after inspecting benchmark failures. These results are retrospective. The shape of the edits, the inspection sequence and the acceptance rule are still engineered. Performance on an independent collection remains unknown.

## Reproduction

We refit the overlay stage from disk for both seeds, checked eligibility on all five collections and reused the saved earlier predictions for breakfast boxes. The other four products retained their archived scores. A separate replay from prototype response maps checked all 550 box masks and the synthetic results.

The [seed 42](shared_overlay_42.txt) and [seed 7](shared_overlay_7.txt) reports use the [standard columns](SHARED_INNER_LANDMARK.md#reproduction). Joint denotes the calibrated vote. The [simulation rows](shared_overlay_challenge.txt) give seed, task, method, selected cutoff for the run, crops, clean alarms, edited hits and mean Dice. Fixed always uses zero.

To regenerate the earlier predictions for eligible products too, run from the project root.

```bash
set -eo pipefail
tmp=$(mktemp -d)
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_overlay_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors} 2>"$tmp/$seed.log" \
    | diff -u "shared_overlay_${seed}.txt" -
done
grep -h ' overlay ' "$tmp/"{42,7}.log | diff -u shared_overlay_challenge.txt -
```
