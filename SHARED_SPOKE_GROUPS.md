# Why a correct count was dismissed

The [previous inspector](SHARED_TIP_WINDOW.md) missed logical bag 057 in both runs. We replayed the [part detector](SHARED_EXTRAS.md) on that photo. Both runs had already found five compact parts and grouped them into three of one type and two of another. Healthy bags normally have two of each. The inspector even had a useful outline ready.

The last check vetoed it. Imagine looking from the center of a nut toward its rim along just one line. A reflection can make that line resemble a washer. A second network checked 64 such lines individually. Its weakest agreement with a proposed identity was 0.576 / 0.575, below healthy cutoffs of 0.582 / 0.587. It also rejected the four-of-one-kind substitution in bag 127 in the second run.

## How much of a part should the network see?

The [new verifier](normal_parts/shared_spoke_groups.py) learns from the same automatically assigned identities. It averages brightness at corresponding distances along equally spaced lines before the network makes a prediction. With two lines it sees opposite sides together. With 64 it sees one average of the entire part.

We fitted seven small networks on the first 96 healthy bags. For each network we recorded its lowest agreement with a learned identity across those bags and 60 healthy validation bags. We selected the network with the highest minimum. Test labels do not enter this calculation.

| Lines averaged together | Minimum agreement, seed 42 | Minimum agreement, seed 7 |
|---|---:|---:|
| 1 | 0.452 | 0.432 |
| **2** | **0.477** | **0.477** |
| 4 | 0.438 | 0.388 |
| 8 | 0.412 | 0.312 |
| 16 | 0.367 | 0.226 |
| 32 | 0.367 | 0.219 |
| 64 | 0.366 | 0.217 |

The minimum selects the model. The fifth percentile of healthy agreement sets its alarm cutoff, as in the [original verification step](SHARED_SUBTYPES.md). With opposite sides paired, agreement on 057 rose to 0.901 / 0.902 against cutoffs of 0.758 / 0.732. The check reviews empty predictions only. It reuses the existing outlines for surplus items and the learned search area for missing types.

## Evaluation on 341 bags

Each pair shows seeds 42 and 7. A hit means at least one correct pixel.

| Decision | Logical hits out of 137 | Mean logical Dice | Pooled logical Dice | Pooled structural Dice |
|---|---:|---:|---:|---:|
| Previous | 136 / 133 | 84.134 / 82.393% | 93.026 / 92.088% | 85.139 / 85.218% |
| Skip verification | 137 / 135 | 84.783 / 83.606% | 93.048 / 92.742% | 49.337 / 49.436% |
| Individual lines | 136 / 133 | 84.134 / 82.393% | 93.026 / 92.088% | 85.139 / 85.218% |
| Average all lines | 137 / 135 | 84.783 / 83.606% | 93.048 / 92.742% | 49.337 / 49.436% |
| **Selected grouping** | **137 / 135** | **84.783 / 83.606%** | **93.048 / 92.742%** | **85.139 / 85.218%** |

Skipping verification or averaging all lines raised large inventory warnings on physically damaged bags 016 and 033. Although both warnings touched the defects, the extra highlighted area drove pooled structural Dice below 50%. The selected model rejected both warnings.

Only 057 changed in the first run. Only 057 and 127 changed in the second. On 057 the inspector correctly highlighted 3,022 / 3,024 of 3,717 annotated pixels, with Dice of 88.87 / 88.89%. On 127 the second run reached 77.20% Dice. Combined Dice rose to 92.896 / 92.596%. Both runs kept the same single healthy alarm among 122 bags and identical physical predictions to their respective baselines. The second run still missed short screws in 095 and 096.

## How sensitive is the selection?

Leaving one healthy score out at a time, without retraining the networks, selected pairs in 154 / 155 of 156 trials. Using only training scores selected 32 lines in both runs. Using only validation scores selected pairs in both. The worst-case criterion is sensitive to individual photos. The candidate groupings and selection rule are design choices informed by benchmark failures. The result remains retrospective.

## Verification and reproduction

We refitted the inventory and verification networks from healthy photos and reused saved predictions from the preceding inspector. A separate replay using stored directional measurements reproduced all bag rows. The final masks matched pixel for pixel on all 341 bags in both runs. An independent count of packed masks reproduced the final Dice scores. The four other collections retained their earlier scores after checking eligibility on healthy examples.

To recompute earlier predictions as well, run from the repository root with the five datasets extracted.

```bash
set -eo pipefail
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_spoke_groups_report "$seed" ~/Downloads/juice_bottle \
    .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors} \
    | diff -u "shared_spoke_groups_${seed}.txt" -
done
```

See [seed 42](shared_spoke_groups_42.txt) and [seed 7](shared_spoke_groups_7.txt) in the [shared report format](SHARED_CONTACT_PATH.md).
