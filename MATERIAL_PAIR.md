# Testing both material reviews on the same prediction

The [paired inspector](material_pair.py) runs the existing scene detector once per photograph. The [shift reviewer](MATERIAL_EVIDENCE.md) and [absence reviewer](ABSENCE_NEIGHBORS.md) independently see the original prediction in the learned camera orientation. Each can add pixels. The combined output is the union, transformed back to the original photograph. A small color warning must match the reconstructed patch pixel for pixel before shift review. Empty predictions stay empty.

This design addresses an ordering problem. An earlier expansion could otherwise prevent the next reviewer from recognizing its input. It also lets us measure each contribution without changing the model initialization or base mask. Agreement between reviewers is not required, so incorrect additions from either reviewer can survive.

## Isolated check

The separate five-product area screens identified three candidate photographs, all breakfast boxes. On these images we supplied the paired inspector with the freshly reconstructed vacancy or color mask described in the linked studies. The camera aligner chose zero turns in each case.

| Seed | Logical image | Original Dice | Shift only | Absence only | Both |
|---|---|---:|---:|---:|---:|
| 42 | 065 | 79.12% | 79.12% | 90.39% | 90.39% |
| 42 | 067 | 79.18% | 79.18% | 89.52% | 89.52% |
| 42 | 080 | 18.46% | 86.00% | 18.46% | 86.00% |
| 7 | 065 | 79.65% | 79.65% | 90.45% | 90.45% |
| 7 | 067 | 79.70% | 79.70% | 89.58% | 89.58% |
| 7 | 080 | 18.46% | 86.00% | 18.46% | 86.00% |

Substituting these three observations in the [baseline replay](FIVE_PRODUCT_PROGRESS.md) projects pooled logical Dice for breakfast boxes from 91.54% to 92.00% and from 91.57% to 92.03%. This assumes the final scene masks match the reconstructed inputs and that all other predictions remain unchanged. The screens used archived mask areas. These were retrospective projections. The fresh comparison below checks the assumption.

## Fresh comparison

Use the paths from [the inventory setup](LIVE_INVENTORY.md). Put breakfast boxes first so the affected collection is evaluated first after all five healthy landmark models have been prepared.

```bash
for seed in 42 7
do
    python -B -u -m material_pair "$seed" "${roots[1]}" "${roots[0]}" "${roots[@]:2}" \
        --checkpoint ".artifacts/five/paired-$seed"
done
```

The evaluator fits from photographs without reading the area archives. It produces four full reports and logs changed counts. Each completed product saves training landmarks for transfer, plus actual, correct and predicted pixel counts in baseline, shift, absence and combined order. Checksums bind these records to their filenames and to the source files, images, annotations, seed and dependency versions in the manifest. Rerunning the same command resumes completed products. A source change requires a separate directory. Keep both seeds separate.

### Fresh breakfast-box measurements

The two completed box checkpoints each contain 275 photographs. The baseline counts matched the earlier replay on every photograph. Only logical images 065, 067 and 080 changed. All three changes matched the isolated comparison above. Healthy and structural predictions had unchanged pixel counts. Each pair below gives seed 42 followed by seed 7.

| Measurement | Original | Shift | Absence | Both |
|---|---:|---:|---:|---:|
| Pooled logical Dice | 91.54 / 91.57 | 91.67 / 91.71 | 91.87 / 91.89 | 92.00 / 92.03 |
| Mean logical Dice | 88.54 / 88.80 | 89.35 / 89.61 | 88.80 / 89.05 | 89.61 / 89.86 |
| Pooled combined Dice | 91.00 / 91.05 | 91.11 / 91.15 | 91.25 / 91.29 | 91.36 / 91.39 |
| Mean combined Dice per defective photo | 77.45 / 77.20 | 77.84 / 77.59 | 77.57 / 77.32 | 77.96 / 77.71 |

The [per-photo results](material_pair_boxes.txt) list seed, photo key and annotation area followed by four pairs of correct and predicted pixel counts in table order. The other four collections are still being checked. The paired model still depends on handcrafted proposals, geometric checks and healthy-image calibration. It cannot recover an entirely missed defect.
