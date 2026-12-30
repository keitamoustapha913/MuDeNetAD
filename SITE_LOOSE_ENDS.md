# Where should the missing partner be?

The [attachment range experiment](SITE_PAIR_MARGINS.md) left five connector photos below 50% logical Dice in each run. Each showed a wire attached to just one body. The previous warning was centered at the typical location of the absent body. That location can be far from the loose end of the actual wire.

## Predicting the absent component

The [optional loose end review](normal_parts/site_pair_margins.py) uses the same network already trained on complete healthy pairs. We find which of the two learned positions is closer to the surviving body. We trace the wire outward and require its tip to be closer to the other position. We reuse the healthy width and color limits to reject unreliable traces.

The network receives the height of the surviving body and the offset of its attachment from the center. It predicts the other body's height and the likely distances from its attachment to each edge. Half the difference between the two estimated distances gives the attachment offset. We subtract that offset from the observed wire tip to position the missing body. The width comes from the surviving body. We assume the tip is near the missing center along the wire and draw an axis-aligned rectangle.

These measurements and projection rules are engineered. No defective photo enters the network fit. We used the benchmark failures to decide which cases to investigate.

## Does the partner supply information?

We hid each side in turn at the feature level on 55 healthy validation pairs with usable traces. The partner network sees only the opposite side. These checks use the measured geometry as the reference. They do not test tracing a wire after physically removing a component.

| Method | Mean absolute attachment error in pixels | Mean absolute height error in pixels |
|---|---:|---:|
| Assume a centered attachment | 23.99 | — |
| Copy the surviving side | 4.92 | 2.48 |
| Predict from the surviving side | 5.08 / 5.20 | 2.25 / 2.17 |
| Shuffle input offsets across photos | 33.63 / 33.82 | 2.60 / 2.59 |

Pairs show seeds 42 and 7. The shuffle uses NumPy's default random generator seeded with 42 and the same row permutation for both offsets. The network uses the partner information, but copying its offset was slightly more accurate.

## Actual missing components

We refit the paired detector and compared all 312 connector photos. Only logical photos 035–046 changed. Both downstream color reviews preserved the changes. All 12 improved at both seeds. No structural or healthy photo changed.

| Method | Mean Dice on the 12 photos |
|---|---:|
| Previous typical site | 50.59% |
| Copy dimensions and center on wire tip | 70.83% |
| Copy dimensions and attachment offset | 80.49% |
| Predict height and attachment offset | 80.50 / 80.58% |

The main improvement comes from finding the tip and accounting for the attachment position. These results do not establish an advantage for neural inference over copying. Among all 108 logical connector photos the lowest Dice is now 58.59 / 58.18%.

## Five-product replay

We replaced only the 12 changed rows in the attachment range experiment. These retrospective estimates await a fresh full evaluation.

| Measure | Before | With loose ends |
|---|---:|---:|
| Connector logical Dice, pooled | 92.772 / 92.662% | 93.424 / 93.310% |
| Mean logical Dice per defective connector | 81.023 / 80.699% | 84.347 / 84.032% |
| Connector combined Dice, pooled | 92.464 / 92.349% | 93.084 / 92.966% |
| Five-product logical Dice, pooled | 91.442 / 91.054% | 91.584 / 91.196% |
| Five-product combined Dice, pooled | 91.033 / 90.593% | 91.161 / 90.721% |
| Mean combined Dice per defective photo | 76.140 / 75.718% | 76.501 / 76.080% |

Eight and seven of the 561 logical cases remain below 50% Dice. Each run has one weak bottle case and the rest are screw bags. The five-product mean structural Dice remains 66.054 / 65.281%.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and compare with `--paired-margins`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --loose-ends "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```
