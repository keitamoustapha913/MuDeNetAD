# Learning which items are present from groups of pictures

Breakfast box 056 has three pieces of fruit. The count is right, but two pieces belong to the type that normally appears only once. The [previous pipeline](SITE_JOINT_PROFILES.md) marked the whole compartment at seed 42 and missed it at seed 7.

## What information was missing?

A summary of colors loses the arrangement of the stem, highlights and skin texture. In a diagnostic using the original compartment mask, a split based on color percentiles assigned an extra minority item to five of 102 healthy test boxes at both seeds. Adding texture percentiles and using the refined centers still gave three such cases. These counts describe the raw classifier before the detector's confidence checks.

## Training from normal groups

The [new model](normal_parts/site_crop_inventory.py) takes groups of 48 by 48 pixel crops around automatically detected centers. The crop size in the original image follows the normal item radius. Three convolutional layers reduce each picture to one score. Each training batch uses random reflections, quarter turns and brightness shifts.

The loss encourages three things. Each item should receive a confident assignment. The network should use both classes. The sum of class probabilities should stay similar across healthy groups. Neither fruit names nor the expected split are supplied. The network learns to divide a group of three into two of one type and one of the other.

We require the less common class to appear in a consistent quantity on at least 90% of validation images. An extra member must score above the strongest extra candidate in healthy images and at least as strongly as the lower tenth percentile of the expected members. We require both types to be present and check the strength of the detected centers. This protects against interpreting a missing item as a change of type.

The network can fill an empty prediction or narrow a warning that covers almost the entire learned region. We assign each pixel within the normal area of movement to its nearest detected center. Both copies of an overrepresented type are marked because either could be the replacement. This keeps the spatial decision independent of fruit names and fixed product coordinates.

The two-class objective and thresholds remain engineered. We inspected benchmark failures while choosing the representation and confidence checks.

## Results on breakfast boxes

We refit the regional pipeline on 351 healthy training boxes, calibrated on 62 healthy validation boxes and evaluated all 275 test photos. Only three logical cases changed in predicted pixel count or overlap. Neither run introduced a healthy alarm. Both produced the same new area and overlap on each changed photo.

| Logical photo | Prior Dice, seeds 42 / 7 | New Dice | Predicted pixels | Annotated pixels | Overlap |
|---|---:|---:|---:|---:|---:|
| 054 | 71.43 / 71.43% | 89.80% | 54,415 | 49,213 | 46,528 |
| 056 | 71.90 / 0% | 94.67% | 58,560 | 61,634 | 56,896 |
| 057 | 77.50 / 77.50% | 90.26% | 56,378 | 56,246 | 50,825 |

## Does grouping matter?

We retained the same 1,053 training crops, randomly shuffled them across groups using the corresponding seed, and trained the same network again. We counted validation boxes where the raw sign of the scores placed exactly one item in the positive class. Both original fits assigned the minority to this class. For both shuffled controls, choosing the opposite sign would give even fewer matches.

| Training groups | Seed 42 | Seed 7 |
|---|---:|---:|
| Original | 58/62 | 58/62 |
| Shuffled | 24/62 | 34/62 |

The confidence checks remain important. Before applying them the network at seed 7 would have classified three healthy test boxes as having an extra minority member. The control demonstrates the contribution of grouping to count consistency. It cannot establish that the internal classes always correspond to human fruit names.

## Five-product replay

The downstream color reviews retained all three new outlines. The remaining regional reviews only fill empty predictions. We replaced those rows in the previous replay. Pairs show seeds 42 and 7.

| Measure | Before | With crop inventory |
|---|---:|---:|
| Logical boxes with overlap out of 83 | 83 / 81 | 83 / 82 |
| Breakfast box logical Dice, pooled | 91.208 / 90.744% | 92.007 / 91.868% |
| Mean logical Dice per defective box | 88.009 / 86.292% | 88.658 / 87.808% |
| Five-product logical Dice, pooled | 90.522 / 90.086% | 90.697 / 90.334% |
| Five-product combined Dice, pooled | 90.203 / 89.720% | 90.359 / 89.943% |
| Mean combined Dice per defective photo | 75.047 / 74.529% | 75.102 / 74.656% |

The second run still misses logical box 074, where the boundary between two materials has shifted. Structural results are unchanged. These retrospective estimates await a fresh five-product fit.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and compare against `--joint-profiles`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --crop-inventory "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```
