# Can the surviving tip show which way a broken piece points?

The [fragment network](SHARED_SITE_FRAGMENT.md) estimates which part is missing from the shape of the remaining colored plastic. A very short fragment can look similar when turned halfway around. On pushpin tray 015 the first run highlighted 479 pixels and missed every pixel of the break. We tested whether a visible metal tip could tell us that the missing plastic was on the opposite side.

## Learning the direction

1. Use the same healthy count screen across five products. Only pushpins qualified. Use the healthy average silhouette to find where the colored body ends. Look just beyond each end in 1,440 aligned training components.
2. Estimate which end carries a tip from brightness and color variation along the center of the window. Use that end as a provisional positive example and the other as a negative. The first network learns this two-way distinction.
3. At test time the model searches 72 directions at five-degree intervals. It can encounter dividers and neighboring pins that it rarely sees when comparing just two ends. A second network also trains on four alternative views per object, obtained by turning the image around two randomly displaced centers. We mark those views as negatives. The narrow version sees only the middle seven rows.
4. For each scoring method, take the stronger of the two ends of each of 1,035 healthy validation components. Use the fifth percentile of these scores as the minimum evidence for a surviving tip. If no direction qualifies, keep the fragment network's prediction. Otherwise place the missing body opposite the detected tip.

The signal control measures brightness and color strength along the center. The contrast control subtracts surrounding activity. The clean control excludes strongly colored pixels using the earlier body threshold before measuring signal strength. The fitting variants also penalize directions where the expected surviving outline differs from the observed one. We divide the squared pixel error by the fragment area and scale it by the range of direction scores.

## Results on 310 pushpin photos

Pairs are seeds 42 and 7. A hit means there is at least one correctly highlighted pixel. The table shows the direct decisions before the optional outline penalty.

| Decision | Structural Dice | Mean structural Dice per damaged photo | Hits of 81 | Combined Dice |
|---|---:|---:|---:|---:|
| Previous fragment network | 74.338 / 70.563% | 64.279 / 62.665% | 71 / 71 | 85.027 / 84.826% |
| Signal | 75.046 / 72.188% | 64.483 / 63.736% | 71 / 71 | 85.037 / 84.850% |
| Contrast | 73.940 / 71.158% | 63.588 / 62.874% | 70 / 71 | 85.022 / 84.835% |
| Network trained on two ends | 71.648 / 69.772% | 61.063 / 61.499% | 67 / 69 | 84.992 / 84.816% |
| Network with alternative views | 74.513 / 72.206% | 64.439 / 64.104% | 71 / 72 | 85.030 / 84.850% |
| Narrow network with alternative views | 74.513 / 72.135% | 64.439 / 64.033% | 71 / 72 | 85.030 / 84.849% |
| Exclude strongly colored pixels | 75.044 / 72.186% | 64.483 / 63.736% | 71 / 71 | 85.037 / 84.850% |

The signal control recovered 299 correct pixels on photo 015 in both runs but lost every correct pixel on 019. Excluding strongly colored pixels failed to prevent that loss. The evidence does not establish that the neighboring yellow body caused the error.

We kept the network trained with alternative views for follow-up. It preserved every earlier hit and recovered 255 pixels on previously missed tray 017 in seed 7. On damaged trays it gained a net 57 / 494 correct pixels and removed 51 / 599 incorrect ones. Across both seeds it retained 78 of 91 logical hits and logical Dice of 85.166 / 85.016%, with 7 / 2 healthy alarms out of 138. The first run still missed 015. The narrow view with the optional fit scored higher in the first run but lower in the second.

This is a retrospective comparison motivated by inspecting test failures. Only 11 fragments qualified, all on damaged pushpin trays. The training views, angular search and decision threshold remain engineered. The experiment misses 10 / 9 damaged trays and remains below 85% structural Dice. The shared five-product inspector is unchanged.

## Reproduction

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.shared_site_anchor_report \
  /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
```

The [report](shared_site_anchor_results.txt) uses the [shape study score columns](SHARED_SITE_SOLIDITY.md#reproduction). The prior row reproduces contact detection. The network row retrains direct fragment prediction. Limits and per-photo score triples follow the order signal, learned, contrast, angles, narrow and clean. Each triple gives the best unpenalized angle, its raw score and silhouette error. The remaining pairs give predicted and correct pixel counts in summary order. Two training runs using independently generated contact predictions produced byte-identical reports.
