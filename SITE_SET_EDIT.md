# Which part changed in a moving collection?

The [texture model](SITE_PATTERN_MASS.md) touched only 9 and 15 of 137 logical bag cases. Marking the whole photo on the same new alarms gave higher pooled Dice. We tested whether learning edits to sets of detected parts gives more useful locations.

## Healthy training only

We reused [mobile discovery](SITE_MOBILE_MATERIAL.md). It proposes a recurring crop from gaps in a learned material map, infers a count from match scores, fits a crop classifier and checks count stability and motion on healthy validation images. In both runs only screw bags qualified. The detector found four parts in 59 of 60 validation photos. Bottles and connectors proposed one part. Boxes and pins failed count stability.

The [edit network](normal_parts/site_set_edit.py) receives the existing eight-dimensional crop embeddings. It trains on four versions of each healthy set.

1. Keep all detected parts.
2. Remove one randomly chosen part.
3. Insert a random crop embedding from the healthy bank.
4. Replace a random part with the donor.

A shared encoder transforms each part. A classifier reads the sum and predicts the edit. A second output scores each candidate using its own representation and the sum of all the others. This output learns which candidate was inserted. No coordinates or input ordering enter either prediction. Donors can be interchangeable with the removed part, so synthetic replacement labels are noisy.

At inference, we compare the detected count directly with the discovered count. When the count agrees, a replacement must beat the intact score by more than both zero and the highest corresponding margin on healthy validation sets with the expected count. As a control, the network can also decide all four classes itself.

A shortage or replacement marks the existing region learned from healthy centers. For an extra part we keep each candidate at least as likely as a uniform guess. This can select multiple visually interchangeable parts. We retrieve the 64 nearest healthy crop embeddings for each selected part, threshold their median grayscale image and use the border to decide foreground polarity. These choices and the broad shortage region are engineered.

## Screw-bag results

Pairs show seeds 42 and 7. Pooled Dice includes healthy false positives. Mean Dice includes every logical image, including misses. A structural alarm means a nonempty prediction on a physically damaged image and does not imply correct localization.

| Method | Healthy alarms / 122 | Structural alarms / 82 | Logical hits / 137 | Mean logical Dice | Pooled logical Dice |
|---|---:|---:|---:|---:|---:|
| Count alone | 0 / 0 | 7 / 7 | 25 / 26 | 10.89 / 11.42% | 32.93 / 35.75% |
| Earlier one-to-one matching | 0 / 0 | 11 / 9 | 52 / 51 | 26.26 / 26.84% | 69.95 / 73.38% |
| Edit training on shuffled sets | 0 / 0 | 11 / 7 | 35 / 26 | 19.79 / 16.04% | 54.57 / 48.28% |
| All four classes inferred | 1 / 2 | 10 / 11 | 50 / 51 | 30.39 / 31.55% | 69.93 / 73.79% |
| Direct count and all candidate circles | 0 / 0 | 10 / 10 | 50 / 51 | 25.63 / 26.84% | 69.50 / 73.38% |
| Direct count and selected circles | 0 / 0 | 10 / 10 | 50 / 51 | 26.52 / 27.80% | 69.64 / 73.54% |
| Direct count and retrieved shapes | 0 / 0 | 10 / 10 | 50 / 51 | 30.39 / 31.55% | 69.94 / 73.81% |
| Same alarms with full photo | 0 / 0 | 10 / 10 | 50 / 51 | 18.00 / 18.01% | 48.95 / 48.33% |
| Same shapes rotated 180 degrees | 0 / 0 | 10 / 10 | 43 / 43 | 18.03 / 19.51% | 53.13 / 58.19% |

On the 12 and 13 logical photos classified as having extra parts, mean Dice rose from 33.57% and 32.76% with all circles to 43.75% and 42.79% with selected circles, then 87.95% and 82.39% with retrieved shapes. These are prediction-defined subsets, not independent defect labels. Selection and shape estimation both contributed. The full model still missed 87 and 86 logical photos. Compared with one-to-one matching it lost two hits at seed 42. The evidence supports better average outlines, with no consistent pooled improvement over matching.

## Combining with the previous five-product experiment

The [routing check](normal_parts/site_set_route.py) uses the compact detector on accepted collections and the previous regional repair plus signed pattern fallback otherwise. All five collections still participate in the leave-one-collection-out repair fits. The edit network learns separately on each qualifying collection's healthy images. Only bags qualified here. The other four collections therefore provide no evidence for transfer of this edit network.

| Mobile option | Pooled logical Dice | Mean logical Dice | Hits / 561 | Healthy alarms / 575 |
|---|---:|---:|---:|---:|
| Previous signed pattern model everywhere | 40.37 / 41.23% | 23.30 / 23.09% | 260 / 253 | 18 / 19 |
| Count alone | 45.34 / 46.42% | 25.38 / 24.89% | 276 / 264 | 18 / 18 |
| Earlier matching | 55.34 / 57.21% | 29.13 / 28.66% | 303 / 289 | 18 / 18 |
| Edit network and retrieved shapes | 55.24 / 57.34% | 30.14 / 29.81% | 301 / 289 | 18 / 18 |

These are retrospective logical localization experiments. They do not replace the stronger hybrid results. The compact detector does not cover the separate elongated parts. The same model still needs to learn those relationships.

## Reproduction

Use the [five roots in the documented order](SITE_SWAP_INVENTORY.md#reproduction).

```bash
python -m normal_parts.site_set_edit_check "${roots[@]}"
python -m normal_parts.site_set_route "${roots[@]}"
python -m unittest discover -s tests -p test_site_set_edit.py
```

A fresh source-photo run reproduced all 18 compact comparison rows and the five qualification decisions at both seeds. The combined comparison reused cached pattern predictions and compact records with matching per-image annotation areas. The routing command recomputes both paths from photos.
