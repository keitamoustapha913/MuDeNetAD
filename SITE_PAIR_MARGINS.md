# How far should a connector warning extend?

The [material boundary replay](SITE_MATERIAL_BOUNDARY.md) left 25 logical connector photos below 50% Dice in each run. On many of these, the detector highlighted the orange tabs while the annotation included the wire and the space occupied by missing or extra terminals.

## Learning from good pairs

The [new review](normal_parts/site_pair_margins.py) uses the [existing neural margin predictor](normal_parts/site_link_edit.py) with measurements from the two automatically located bodies. It traces the wire, measures where it meets each body in that body's tilted coordinate system and estimates the distance to each end. We obtained traces on 333 of 360 training photos and 55 of 60 validation photos.

One network estimates the expected height and the 10th and 90th percentiles of the two attachment distances from the opposite body. Another makes the same predictions from wire color. If the opposite body predicts a height outside the largest healthy error plus two pixels, we use that prediction. Otherwise the color model gets the same check. We limit the warning on each side to the predicted change in height and the plausible attachment range. The result follows the tilt and width of each observed body.

The first prototype also proposed size changes on four damaged wires. Their colors were far outside the healthy collection. We now reject unfamiliar colors using the existing surface review's distance rule. We also reject overly thick traces, ambiguous pairs and small bodies. Surface warnings retain priority. The review only redraws existing alerts, so it cannot recover a completely missed photo.

## What changed?

We refit the paired detector on the connector collection and compared all 312 test photos with the previous paired detector. The two subsequent color checks preserved all 21 changed results. Both training seeds improved every affected photo (logical 012–020 and 071–082). No healthy or damaged photo changed. Pairs below show seeds 42 and 7.

| Outline on the 21 changed photos | Mean Dice | Lowest Dice |
|---|---:|---:|
| Previous | 34.24 / 34.43% | 21.92 / 21.92% |
| Same predicted change at both ends | 70.17 / 69.68% | 50.12 / 50.35% |
| With learned attachment ranges | 79.52 / 78.63% | 58.87 / 58.18% |

Much of the gain comes from using the whole body width and wire. Learned limits improved on the symmetric control in 16 of 21 photos at each seed. Five connector photos remain below 50% Dice in each run. In all five, only one body was visible, so this method abstained.

## Five-product replay

We replaced only the changed rows in the material boundary replay. These are retrospective estimates pending a complete fresh run. The decision to investigate size and filter unfamiliar wires used benchmark feedback. The geometry extraction and choice of when to apply the networks are still engineered.

| Measure | Previous | With attachment ranges |
|---|---:|---:|
| Connector logical Dice, pooled | 89.650 / 89.656% | 92.772 / 92.662% |
| Mean logical Dice per affected connector photo across all 108 | 72.219 / 72.105% | 81.023 / 80.699% |
| Connector combined Dice, pooled | 89.500 / 89.494% | 92.464 / 92.349% |
| Five-product logical Dice, pooled | 90.787 / 90.418% | 91.442 / 91.054% |
| Five-product combined Dice, pooled | 90.440 / 90.017% | 91.033 / 90.593% |
| Mean combined Dice per defective photo | 75.182 / 74.783% | 76.140 / 75.718% |

Across five products 13 and 12 logical photos remain below 50% Dice. Structural Dice remains 87.329 / 86.466% pooled and 66.054 / 65.281% averaged per damaged photo.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and compare against `--material-boundary`. For the symmetric control pass `bounded=False` to `site_pair_margins.review`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --paired-margins "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```
