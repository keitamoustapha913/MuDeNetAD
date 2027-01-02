# Learning how far a mark extends

A surface warning has two jobs. It must attract attention to the right item and draw an accurate outline around the damage. The [previous check](SHARED_SURFACE_RANK.md) used the same fraction of peak strength on every new warning. On breakfast box 057 in the second run it marked only 280 of 1,979 damaged pixels. On box 065 in the first run, keeping the entire warning marked 7,833 pixels for a defect of only 746 pixels. A wider outline can help one picture and hurt another.

## What the network learns

We keep the existing decision about which items deserve a warning. A small neural network looks at each pixel inside an accepted region. We train it to answer one question. When a patch was pasted onto this item, was this pixel actually changed?

- Use the first 96 healthy training photos and three random edits per detected item. The pasted patch supplies its own training mask. Include positive response regions away from the simulated edit as negative examples.
- Combine the nine measurements of a [whole warning](SHARED_SURFACE_RANK.md) with six local measurements. These are the pixel response, two neighborhood averages, its response relative to usual variation, its fraction of the local peak and its distance from the region boundary.
- Fit two hidden layers of 32 and 16 units with binary cross entropy over 500 batches of 1,024 pixels. The underlying surface detector stays fixed.
- Generate new edits on healthy validation items using healthy training donors. Choose the probability cutoff that maximizes mean Dice per simulated edit across 19 cutoffs from 0.05 to 0.95. Give a simpler comparison based on the fraction of peak strength the same calibration opportunity.

At inspection time we redraw only warnings from the [patch check](SHARED_SURFACE_SWAP.md) or the subsequent warning classifier. Earlier predictions pass through unchanged. If a replacement would erase every warning in a photo, retain the previous outline. This check cannot find damage on a photo that never received a warning.

## Results on 275 breakfast boxes

Pairs show seeds 42 and 7. Healthy validation edits selected relative cutoffs of 0.45 / 0.30 and learned probability cutoffs of 0.25 / 0.30.

| Outline | Logical Dice | Structural Dice | Combined Dice | Mean Dice per damaged photo |
|---|---:|---:|---:|---:|
| Previous | 86.107 / 84.746% | 87.779 / 87.169% | 86.517 / 85.364% | 50.649 / 43.752% |
| Calibrated fraction of peak | 86.107 / 84.731% | 87.869 / 87.272% | 86.538 / 85.378% | 51.053 / 44.624% |
| Learned probability above 0.5 | 86.107 / 84.723% | 87.880 / 87.252% | 86.540 / 85.366% | 50.913 / 44.313% |
| **Calibrated network** | **86.107 / 84.730%** | **87.883 / 87.268%** | **86.541 / 85.375%** | **51.080 / 44.562%** |

The calibrated network improved mean and pooled structural Dice in both runs and slightly improved combined Dice. Calibrating the simpler fraction alone gave similar gains and edged out the network in the second run. These experiments support learning the outline from healthy examples but provide little evidence that the extra network is essential.

In the second run, box 057 went from 280 correct pixels out of 280 highlighted to 1,034 out of 1,044. In the first run, box 053 lost 278 correct pixels while removing 2,678 incorrect ones. Both runs still missed every damaged pixel in 29 / 38 of 90 boxes. Logical hits stayed at 76 / 78 of 83, and healthy alarms stayed at 1 / 3 of 102.

The second run lost 0.016 percentage points of logical Dice. The network trimmed two misplaced regions, including box 046 where correct pixels dropped from 3,624 to 1,659. A surface edit is an imperfect training example for a misplaced item. Distinguishing an unexpected object from damage to part of an object remains important.

This comparison is retrospective. The same test photos guided development. Both runs use the same test split, and only four physical photos per run were affected. The experiment retains hand-designed warning checks, features and synthetic edits.

## Reproduction

From the repository root, run the following command in the existing vision environment.

```bash
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_surface_extent_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors}
done
```

The report regenerates the predictions before the two surface checks. For the recorded runs we used saved masks from that stage, retrained the surface checks and verified the previous inspector's aggregate scores. A separate replay using stored crop responses reproduced the new scores. Only breakfast boxes qualified after checking all five products on healthy images. The other four retain their archived scores.

The [seed 42](shared_surface_extent_42.txt) and [seed 7](shared_surface_extent_7.txt) reports list the two cutoffs, then logical Dice, logical hits, structural Dice, physical hits, combined Dice and healthy alarms for each method. Recomputed rows also show mean structural Dice and the number of misplaced nonempty structural warnings.
