# How far can a material boundary move?

After the [crop inventory experiment](SITE_CROP_INVENTORY.md), the remaining logical miss at seed 7 was breakfast box 074. The classifier gave the neighboring food an average probability of 33.8% inside the cereal region. The maximum over 62 healthy validation boxes was 11.3%. The old material review only drew outlines after a separate regional alarm, so this evidence did not reach the output.

## Learning the normal range

The [boundary review](normal_parts/site_material_boundary.py) reuses the neural material classifier. Its training labels come from the interiors of automatically discovered regions. We look for a compartment with two subdivisions and choose the axis along which their centers are farthest apart.

For each possible dividing line we add up the probability of the first material on one side and the second on the other. The line with the highest total is our estimate of where the materials meet. We measure the range of these positions over 351 healthy training images and 62 healthy validation images. In the two runs the ranges were 30–40 and 31–40 in units of eight pixels. The estimated boundaries on 074 were 24 and 25.

We require a convincing split in the healthy collection. On a new photo both sides must still contain substantial areas of the corresponding materials. We check the weaker side's mean probability against the lowest healthy value with a tolerance of half the observed range. The smaller side must cover at least half the area of its smallest healthy example.

The boundary supplies a limit for normal movement. We highlight patches classified as the expanding material beyond this limit, allowing the observed edge to be uneven. We preserve whole-compartment and whole-material warnings and avoid replacing alarms in other compartments.

## Decisions informed by failures

On damaged box 075 at seed 7, replacing a whole-compartment warning with a strip would have reduced Dice from 95.43% to 16.68%. We kept the whole-compartment decision. We also compared a straight strip with per-column estimates and smoothed material probabilities. These choices used feedback from benchmark failures. The underlying representation assumes a mainly axis-aligned division between two materials.

## Verification

We refit both regional models on the breakfast box collection. Six logical cases changed in predicted pixel count or overlap among the 275 test photos. Both downstream color reviews retained those results. The remaining regional reviews fill empty predictions. Pairs show seeds 42 and 7.

| Logical photo | Prior Dice | New Dice |
|---|---:|---:|
| 071 | 72.58 / 69.11% | 93.22 / 86.57% |
| 073 | 76.85 / 78.98% | 78.67 / 80.50% |
| 074 | 62.63 / 0.00% | 86.17 / 79.60% |
| 076 | 72.13 / 73.35% | 76.94 / 77.49% |
| 077 | 68.37 / 71.38% | 74.20 / 76.80% |
| 080 | 69.85 / 67.92% | 93.04 / 86.59% |

Rotating the learned probability maps and regions by 90 degrees rotated all six and seven raw proposals exactly, including the rejected structural proposal. This tests the boundary review in isolation. It does not test retraining the classifier on rotated photographs. Shuffling spatial positions inside the compartment of every healthy probability map using the same permutation removed all proposals at both seeds.

## Five-product replay

We replaced the changed rows in the [crop inventory replay](SITE_CROP_INVENTORY.md). The five-product numbers are retrospective estimates until a fresh end-to-end run confirms them.

| Measure | Before | With learned boundary range |
|---|---:|---:|
| Breakfast box logical Dice, pooled | 92.007 / 91.868% | 92.428 / 92.254% |
| Mean logical Dice per defective box | 88.658 / 87.808% | 89.620 / 89.336% |
| Five-product logical Dice, pooled | 90.697 / 90.334% | 90.787 / 90.418% |
| Five-product combined Dice, pooled | 90.359 / 89.943% | 90.440 / 90.017% |
| Mean combined Dice per defective photo | 75.102 / 74.656% | 75.182 / 74.783% |

Both runs now overlap all 561 logical defects. That includes very weak overlaps. At seeds 42 and 7, respectively, 33 and 32 logical photos score below 50% Dice. Splicing connectors account for 25 of these cases in each run. Structural overlap remains 364 and 361 out of 432, with 66.054% and 65.281% mean structural Dice per defective photo. Neither run flagged a healthy photo.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and compare with `--crop-inventory`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --material-boundary "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```
