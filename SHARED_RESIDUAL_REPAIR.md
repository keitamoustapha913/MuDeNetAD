# A damaged part can look like a missing part

The [inventory detector](SHARED_RESIDUAL_COUNT.md) marked the whole enclosure when it could not find enough compact parts. That is a reasonable search area when a freely moving object is missing. It is a costly mistake when a piece is still there.

In seed 42, damaged bags 017 and 041 each triggered a 146,170-pixel warning. The actual damage covered 697 and 928 pixels. Those two predictions alone used nearly twice as many pixels as all 82 physical defect annotations combined. A closer look showed a broken outline in one case and discoloration in the other. The fourth compact response fell below the smallest fourth response in training.

## A second search for surviving features

The [review](normal_parts/shared_residual_repair.py) learns from the first 96 healthy training photos and calibrates with 60 healthy validation photos. The earlier detector supplies candidate centers. No annotated defect or manually supplied part position enters training.

* Encode local brightness changes, edge strength and edge direction. Opposite directions share the same representation so a light edge and a dark edge can support the same outline.
* Train a small convolutional classifier on patches at the discovered centers. Rotate them and vary brightness. After each training round collect strong responses away from known centers as examples of misleading background.
* In the partial version, replace a randomly chosen portion of a positive patch with background features. The intact control skips this substitution. Each model gets its own cutoff at the 99th percentile of the strongest remaining responses in healthy photos.
* On an apparent shortage, hide the stronger compact matches from the second search. Accept only candidates within the observed training center range. Keep a broad warning if the earlier texture check independently reports a material shortage.
* Refine a recovered center with the average healthy edge pattern. Learn a bright silhouette by thresholding the median healthy patch. Highlight the part of that silhouette which is unexpectedly dark.

## Local color changes

We record which combinations of blue, green and red occurred in healthy images, grouping every four intensity levels together. Each pixel receives a score based on its distance to the nearest observed color. Smooth those scores and add them within connected regions. A region must exceed the strongest healthy region in validation and in two checks where one half of training supplies the colors and the other half supplies the queries.

This is a statistical control. It can turn a silent photo into a local warning. In the combined method it also supplements a recovered partial part. Other existing warnings remain unchanged.

## Controlled erasure test

The [validation probe](normal_parts/shared_residual_occlusion.py) takes four automatically estimated centers from each of 60 healthy validation photos. For each of these 240 trials, suppress the other three centers and search for the target. Cover a strip of the target patch with the local median color, rotating the side across trials. Only the original training photos supply the cutoff in this probe. The main evaluation also uses healthy validation for calibration.

A recovery means the top response clears the cutoff and lies within 3.5 cells of the original estimated center on the 160 by 110 map. After full erasure, any above-cutoff response counts as an alarm anywhere in the photo. The table shows seeds 42 and 7.

| Probe | Intact training | Partial training |
|---|---:|---:|
| Unchanged, recovered | 240 / 240 | 240 / 240 |
| One third covered, recovered | 239 / 240 | 240 / 240 |
| Half covered, recovered | 227 / 231 | 237 / 235 |
| Entire patch covered, alarms | 5 / 9 | 44 / 16 |

Training with artificial occlusion improved recovery when half the patch was covered. It also produced more alarms after full erasure. None of those full-erasure alarms were within the center tolerance. This diagnostic uses estimated centers, repeated photos and an artificial fill that can leave a visible boundary. It measures the second search before the spatial and missing-material checks. It does not measure real missing-part performance.

## Screw bag results

Both runs kept the original logical Dice of 90.675 / 89.669% and found part of 115 of 137 logical defects. Healthy alarms stayed at 1 / 0 of 122. A physical hit below means at least one predicted pixel overlapped the annotation. It does not imply a precise outline.

| Method | Structural Dice | Physical hits of 82 | Combined Dice |
|---|---:|---:|---:|
| Previous inventory model | 1.637 / 2.126% | 4 / 4 | 87.952 / 87.809% |
| Second search with intact patches | 3.911 / 3.883% | 4 / 4 | 89.721 / 88.702% |
| Second search with partial patches | 3.911 / 3.883% | 4 / 4 | 89.721 / 88.702% |
| Color alone on silent photos | 5.220 / 7.359% | 15 / 15 | 88.011 / 87.869% |
| Partial search and color | 13.572 / 13.582% | 15 / 15 | 89.781 / 88.763% |

In seed 42 the combined warning on bag 017 shrank to 539 pixels, 280 of them correct. On bag 041 it shrank to 1,037 pixels, 877 of them correct. Seed 7 had only one of these broad warnings, on 041. It shrank to 1,036 pixels, with 875 correct. The 11 newly detected photos were the same in both runs.

The second search reduced false-positive area. It did not recover an additional photo by itself. The color check found 11 more physical defects in both runs. The intact and partial controls tied on the real benchmark. The synthetic erasure result alone does not establish that training with occlusion helped the actual inspection.

**The standalone model still misses 67 of 82 damaged bags per run.** A high combined Dice conceals that problem. Many large missed defects are unfamiliar objects whose colors resemble normal metal. A priority is to identify material that remains unexplained after accounting for the visible inventory.

Only screw bags qualified through the earlier compact part checks across five products. The main five-product inspector is unchanged. The review uses engineered cutoffs and visual features. Test errors informed development, so an independent evaluation is still needed.

## Reproduction

The [main report](shared_residual_repair_results.txt) checks the previous score rows. Change rows give the test group, zero-based index within the group, actual pixels, old intersection and prediction size, then new intersection and prediction size. Score rows list logical Dice and hits, structural Dice and hits, combined Dice, healthy alarms and mean logical Dice per photo. The [erasure report](shared_residual_occlusion_results.txt) lists seed, fraction covered and trials. For intact and then partial training, it gives counts of nearby top responses, nearby responses above cutoff and all top responses above cutoff.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m normal_parts.shared_residual_repair_report verify \
  ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
  .artifacts/five/pushpins .artifacts/five/splicing_connectors
python -B -m normal_parts.shared_residual_occlusion verify .artifacts/cross/screw_bag
python -B -m unittest tests.test_shared_residual_repair
```
