# Learning how far a tray defect extends

A transparent object may have an obvious edge and an almost invisible middle. The [previous gap check](SHARED_GAP.md) expanded every warning in the same photo by the same distance. On photo 022 this highlighted 17,290 pixels for a defect covering 8,878. We tested whether a network could learn which nearby pixels belong to the same defect.

## Training without real defect labels

1. Use the existing inventory model to locate the area where objects move. Identify exposed gaps in each healthy photo.
2. Place two simulated inserts per photo, one at a time. Each is a translucent rectangle or ellipse with a random rotation, brightness change and two shaded rims. The training label is the part of the shape inside the gap.
3. Keep examples that trigger the existing texture alarm. Of 192 training attempts, 117 and 119 qualified for seeds 42 and 7. Sample 1,024 candidate pixels from each qualifying edit.
4. Predict membership from 13 measurements per pixel. These describe distance to the warning and gap boundary, strength and spread of the signal, and local averages at four scales. Two hidden layers of 32 units train for 600 updates.
5. On 62 separate healthy validation photos, 77 and 70 of 124 simulated edits triggered the alarm. Choose the cutoff with the highest average Dice across those edits, counting the whole simulated defect even outside the candidate area. Both runs selected 0.4 from 0.1 through 0.9. Synthetic mean Dice was 68.44% and 65.27%.

The network only redraws a confirmed gap warning. If calibration is unavailable or the network returns an empty outline, the old adaptive outline remains. Earlier warnings from the [loose material stage](SHARED_LOOSE_PATCH.md) and its predecessors are preserved.

## Results on real breakfast boxes

Each pair shows seeds 42 and 7. The report's prior row is the input before gap inspection. The adaptive row reproduces the previous inspector.

| Outline | Pooled structural Dice (%) | Mean per damaged photo (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Fixed expansion | 88.404 / 87.932 | 61.363 / 58.200 | 88.731 / 87.503 |
| Previous adaptive expansion | 88.340 / 87.871 | 61.407 / 58.244 | 88.716 / 87.489 |
| Network at 0.5 | 88.527 / 88.041 | 61.546 / 58.177 | 88.760 / 87.529 |
| Network with simulated calibration | 88.515 / 88.062 | 61.529 / 58.307 | 88.757 / 87.534 |

The calibrated network improved both measures of structural overlap in both runs. The 0.5 cutoff did slightly better in the first run and reduced mean overlap in the second. We retained the cutoff selected on simulated examples.

| Photo | Actual pixels | Predicted pixels | Correct pixels | Previous Dice (%) | Learned Dice (%) |
|---|---:|---:|---:|---:|---:|
| 006 | 14,560 | 13,867 / 11,279 | 11,182 / 10,049 | 68.12 | 78.67 / 77.78 |
| 015 | 6,383 | 3,222 / 2,890 | 2,146 / 1,819 | 41.06 | 44.69 / 39.23 |
| 019 | 1,466 | 3,369 / 3,501 | 1,249 / 1,206 | 55.82 | 51.66 / 48.56 |
| 022 | 8,878 | 9,970 / 8,575 | 5,541 / 5,494 | 57.83 | 58.80 / 62.96 |

On 022 the smaller outline reduced false positives at a cost of over 2,000 correct pixels per run. On 019 the wider outline reduced Dice in both runs. Only these four photos changed. Coverage remained 74 and 70 of 90 damaged boxes with 1 and 3 false alarms among 102 healthy boxes. Logical results were unchanged.

This is a small retrospective improvement. The texture trigger, candidate features and simulated shapes remain engineered. The network cannot recover cases missed by the trigger. Neither seed tests transfer to new products.

## Reproduction

Run from the repository root with the five extracted collections.

```bash
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_gap_extent_report "$seed" ~/Downloads/juice_bottle \
    .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors} \
    | diff -u "shared_gap_extent_${seed}.txt" -
done
```

This command refits the earlier inspector for eligible collections. Recorded runs used saved loose material predictions, refitted the inventory and gap checks, and verified the previous adaptive scores. A separate training replay and pixel count checked the breakfast box rows. Only breakfast boxes qualified, so the four other products retained archived scores. See [seed 42](shared_gap_extent_42.txt) and [seed 7](shared_gap_extent_7.txt) in the [connector report format](SHARED_CONTACT_PATH.md).
