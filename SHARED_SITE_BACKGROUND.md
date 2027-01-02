# Do background changes give simulated damage away?

A healthy tray photographed twice has slightly different shadows and reflections. In the [previous experiment](SHARED_SITE_DETAIL.md), removing a pin during training also replaced the background across its whole position with a median image. That gave the network a possible shortcut. It could learn to look for missing background variation.

## Paired check

We kept the 15 positions learned from the same 96 training trays and the same 69 healthy calibration trays. For each of the 1,035 calibration positions we removed the colored silhouette in two ways.

1. Replace all brightness measurements by the training median. The resulting inputs are identical, so this is one repeated control.
2. Replace brightness only where the colored silhouette had nonzero coverage. Keep the rest of the original photo, including any weakly colored features outside that silhouette.

Both versions have exactly the same empty silhouette. Neither is a photograph of a real vacancy. The second version measures sensitivity to the information outside the silhouette. We also evaluate identical partial cuts with and without background preservation.

## Training comparisons

The [edit generator](normal_parts/shared_site_edits.py) changes only the extra brightness channels. The network, random choices, starting weights, label masks, healthy validation calibration procedure and test photos are unchanged. The same qualification check ran on the five products. Only pushpins qualified, with 15 colored groups in every sampled healthy training and validation photo.

* **Original** replaces the entire position for a vacancy and one side of a line for a cut. A surplus combines both images wherever the added brightness deviation has greater magnitude.
* **Vacancy** limits replacement to the removed silhouette for complete vacancies.
* **Cut** limits replacement to the removed silhouette for partial cuts.
* **Both** uses both restrictions.
* **All** also limits the surplus overlay to the added silhouette.

Each model sets its own alarm limits from healthy validation photos. No real defect labels enter training. These retrospective comparisons reuse a benchmark examined during development.

## Real pushpin results

Pairs give seeds 42 and 7. We use the union of all three predicted masks on 310 test photos. Dice scores pool pixels and include healthy false alarms. A hit requires one correctly highlighted pixel.

| Preserved background | Logical Dice | Structural Dice | Combined Dice | Logical hits of 91 | Structural hits of 81 | Healthy alarms of 138 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 17.772 / 17.565% | 9.236 / 8.333% | 17.295 / 16.994% | 43 / 45 | 16 / 19 | 6 / 8 |
| Vacancy | 85.150 / 84.897% | 12.193 / 18.409% | 83.466 / 83.853% | 78 / 77 | 16 / 16 | 2 / 0 |
| Cut | 84.662 / 78.522% | 16.675 / 22.027% | 83.551 / 77.703% | 78 / 74 | 16 / 18 | 4 / 3 |
| Both | 85.166 / 85.053% | 20.949 / 21.100% | 84.351 / 84.199% | 78 / 78 | 14 / 16 | 5 / 1 |
| All | 85.200 / 85.041% | 25.479 / 24.197% | 84.534 / 84.332% | 78 / 78 | 14 / 16 | 0 / 1 |

Preserving background in vacancies alone restored most of the logical score. Changing cuts alone also recovered many logical hits. All four classes share a network, so training one kind of edit can affect the others.

Compared with the [silhouette control](SHARED_SITE_DETAIL.md), preserving background in all edits reduced healthy alarms from 13 / 4 to 0 / 1 while retaining similar pooled logical Dice. Structural Dice was higher in one seed and lower in the other. Against the original full-brightness model the structural score improved, but fewer damaged photos had any overlap. The dedicated partial damage output alone touched only 1 / 3 of 81 damaged trays. This remains an experimental model and does not replace the shared inspector.

## What changed when only the background changed?

Every trained model detected the uniformly blank control. Here are the vacancy alarms out of 1,035 when the background was preserved.

| Training | Seed 42 | Seed 7 |
|---|---:|---:|
| Original | 5 | 11 |
| Vacancy | 1,035 | 1,035 |
| Cut | 1,029 | 800 |
| Both | 1,035 | 1,035 |
| All | 1,035 | 1,035 |

The original model depended strongly on information outside the silhouette. Preserving that information also changed which partial cuts it could locate. The original model scored 33.878 / 24.085% Dice on the original synthetic cuts and only 1.345 / 1.257% on the same cuts with backgrounds preserved. Training with all three corrections raised the latter scores to 9.515 / 11.679%. A remaining limitation is that the target excludes thin features that the silhouette itself cannot capture.

## Reproduction

The four corrected models reproduced all test and synthetic cut rows byte for byte in a second run. The original model reproduced the previously archived full-brightness results. The second runs added the paired vacancy audit.

```sh
for mode in none vacancy cut both all; do
  echo "$mode"
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.shared_site_edits_report \
    --audit --detail fine --preserve "$mode" dedicated /data/juice_bottle /data/breakfast_box \
    /data/screw_bag /data/pushpins /data/splicing_connectors
done
```

The [report](shared_site_background_results.txt) follows the [site edit format](SHARED_SITE_EDITS.md#reproduction). Vacancy rows give total positions, blank alarms and preserved-background alarms. Local cut rows give sharp cut count, recognized cuts and pooled Dice with the background preserved.
