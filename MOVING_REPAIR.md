# Distinguishing a damaged part from a missing one

The [moving inventory experiment](MOVING_PATCHES.md) gave the same broad shortage warning on 13 logical and 13 structural images. On the latter, just 8,909 of 1,373,957 highlighted pixels overlapped the damage. Reviewing the candidate locations showed several damaged parts were still among the matches. This made the visibility decision a useful place to intervene.

## Experiment

We trained two small neural networks from the same 360 normal bags. One predicts whether a crop contains a part. The other predicts which pixels were covered up. For each synthetic example a random straight boundary hides a portion of the crop under a flat shade sampled from a lower-ranked match. The examples do not assume any particular position, type or outline. The existing patch proposals still carry their appearance and motion assumptions.

We compared these versions on all 341 bag test images at seeds 42 and 7.

- **Base** keeps the original variable inventory detector.
- **Intact** trains the presence classifier on the original crops. On a shortage of one item it searches the remaining candidates for a match sufficiently far from the accepted items.
- **Erased** trains the same presence classifier on partially hidden crops. The decoder sees identical synthetic examples in both versions. A recovered candidate replaces the shortage region with its predicted damage.
- **Recount** lets the erased model reconsider all candidates independently when the base reports a shortage. We require a single score threshold to separate the expected number from the remaining matches on every healthy validation image. If the count is restored, the largest predicted damage must exceed the 95th percentile of predicted area on accepted validation parts. Otherwise we inspect type counts again.

The intact and erased models use the same validation separation rule after excluding overlapping candidates. The recount changes several decisions together, so its effect cannot be assigned to any one change.

## Results

Each pair lists seed 42 then seed 7. These scores describe the standalone inventory experiment. It does not inspect every kind of damage. The 122 healthy photos contribute false positives to both pooled metrics.

| Method | Broad shortages on damaged bags | Structural pooled Dice | Mean structural Dice | Structural overlap out of 82 | Logical pooled Dice | Logical overlap out of 137 |
|---|---:|---:|---:|---:|---:|---:|
| Base | 13 / 13 | 1.42 / 1.41 | 1.33 / 1.29 | 20 / 19 | 27.92 / 27.93 | 49 / 49 |
| Intact | 8 / 7 | 1.88 / 1.83 | 4.57 / 4.77 | 19 / 18 | 27.92 / 27.93 | 49 / 49 |
| Erased | 4 / 4 | 2.47 / 2.47 | 6.58 / 6.50 | 19 / 18 | 28.25 / 28.26 | 48 / 48 |
| Recount | 2 / 2 | 3.10 / 2.94 | 7.21 / 5.58 | 18 / 15 | 28.25 / 28.26 | 48 / 48 |

Healthy alarms stayed at two and one. The erased classifier recovered more partial objects than its intact control at both seeds. The recount reduced the total predicted pixels on structural and healthy photos from 1,407,895 to 249,722 at seed 42 and from 1,400,353 to 242,205 at seed 7. Some earlier overlap came from painting almost the entire product. The reduction also cost real coverage. Both recounts cleared damaged bags 004 and 049 and lost overlap on logical bag 094. Seed 7 also cleared 019 and chose the wrong patch on 025. Bags 041 and 074 retained broad warnings.

At seed 42, the nine local structural replacements averaged 55.16% Dice. The [full inspector](five_fresh_42.txt) averaged 73.78% on those same photographs and won seven of the nine comparisons. We kept the full inspector unchanged. The combination of missed damage and varying selection suggests improving the evidence for which specific crop is damaged before using this as an alternative to the existing detector.

## Reproduction

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m moving_repair_check "$BAGS"` and `python -B -m unittest tests.test_moving_repair`. The [report](moving_recount_results.txt) includes thresholds, split summaries, and each alert or cleared shortage with its annotated, overlapping and predicted pixel counts. The first three variants matched their initial independent run exactly. All base alert records also matched [the earlier inventory study](moving_separate_results.txt). We used development failures to choose the experiments. The measurements do not establish blind generalization.
