# Do transferred boundary edits still help after the joint review?

The [first comparison](OUTLINE_EDIT.md) started before the inventory, outline, conflict and surface corrections. Applying another boundary network after the existing one could undo an improvement. We evaluated that interaction against the [direct five-product benchmark](SURFACE_JOINT.md).

## Evaluation order

The [runner](joint_edit_check.py) loads all 1,568 upstream seed 42 predictions, refits the original inventory, boundary and conflict checks and verifies pixel counts against the direct benchmark for every nonempty warning. It also checks the archived inputs and verifies that the early checks never change whether a photo is flagged. Empty masks skip the new review. The previous surface additions on breakfast boxes 066 and 069 are carried forward from verified counts. No surface model retraining is needed for this comparison.

Two additional fits use seeds 42 and 7. For each target collection, the new boundary and matching networks train solely on the other four products. The patch scorer reuses the corresponding network from the conflict review and calibrates using the target's healthy validation photographs. Neither the upstream inspector nor the entire review is held out from that product.

- **Local** edits a narrow band around the current mask if the transferred model gives the new pixel class more than 95% confidence.
- **Vote** also requires the local patch prediction to agree on the new value and a patch outline to overlap the original.
- **Match** adds a learned check that both outlines could refer to the same region.
- **Consensus** requires the two fits to agree on each edit. A disagreement preserves the original pixel.

We compare adding only, removing only and editing in both directions. Edits cannot clear an entire warning. No product label, defect type or annotation enters the edit decision. The code still uses engineered training perturbations, confidence levels and voting rules.

## Reproduction

Use the vision environment and the previous upstream archives. The five small result files contain base64-encoded compressed JSON. For each changed photograph and method, the four integers are additions, correct additions, removals and correct pixels removed. The [report](joint_edit_report.py) verifies the count bounds and checks the subset relationship between stricter and looser decisions. Its metrics are pooled logical, structural and combined Dice and mean structural Dice per damaged photo. The last fields show targets passed and photo wins, losses and ties for logical and physical defects among proposals.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for i in 0 1 2 3 4
do
    python -B -m joint_edit_check "$i" "${roots[@]}" | cmp - "joint_edit_$i.txt" || exit 1
done
python -B -m joint_edit_report
python -B -m unittest tests.test_joint_edit tests.test_outline_edit tests.test_outline_correspondence
```

## Results on the five-product benchmark

All scores are percentages. Pairs list seed 42 followed by seed 7. The baseline uses the verified final counts including the surface additions. This comparison excludes the separate optional breakfast overlay replay.

| Decision | Pooled logical | Pooled structural | Pooled combined | Mean structural per photo | Pooled passes |
|---|---:|---:|---:|---:|---:|
| Direct baseline | 94.053 | 88.703 | 93.514 | 75.551 | 15 |
| Local | 94.175 / 94.181 | 88.859 / 88.854 | 93.638 / 93.643 | 75.446 / 75.455 | 14 / 15 |
| Vote | 94.164 / 94.165 | 88.777 / 88.760 | 93.620 / 93.620 | 75.565 / 75.561 | 15 / 15 |
| Match | 94.076 / 94.063 | 88.734 / 88.720 | 93.538 / 93.524 | 75.612 / 75.577 | 15 / 15 |
| Match, additions only | 94.057 / 94.057 | 88.710 / 88.709 | 93.518 / 93.517 | 75.625 / 75.586 | 15 / 15 |
| Asymmetric | 94.163 / 94.165 | 88.775 / 88.759 | 93.620 / 93.619 | 75.627 / 75.584 | 15 / 15 |
| Asymmetric consensus | 94.130 | 88.740 | 93.586 | 75.586 | 15 |

The local model improved pooled scores but lowered the structural average per photo in both fits. Adding a patch vote reversed that decline. Restricting additions to matched outlines helped the average further, while restricting removals lost most of the logical improvement. We therefore also tested an asymmetric rule that removes pixels with a vote and adds pixels with a match. This choice followed inspection of the separate results. The difference between the vote and asymmetric rules in pooled combined Dice is less than 0.001 percentage points in each run.

| Product | Asymmetric logical | Asymmetric structural | Asymmetric combined | Mean structural per photo |
|---|---:|---:|---:|---:|
| Juice bottles | 88.89 / 88.72 | 87.29 / 87.17 | 88.68 / 88.52 | 79.04 / 78.87 |
| Breakfast boxes | 92.85 / 92.86 | 89.56 / 89.56 | 92.05 / 92.05 | 69.34 / 69.35 |
| Screw bags | 96.19 / 96.22 | 85.23 / 85.22 | 95.96 / 95.99 | 75.89 / 75.90 |
| Pushpins | 94.60 / 94.65 | 85.09 / 85.15 | 94.45 / 94.50 | 80.56 / 80.46 |
| Splicing connectors | 95.94 / 96.01 | 89.53 / 89.58 | 95.59 / 95.66 | 73.55 / 73.60 |

Asymmetric editing improved 168 and 141 physical photos and harmed 71 and 61. The complete miss count stayed at 15 of 432. Pushpin structural Dice slipped from 85.19% in both fits. On that product the two patch votes agreed on removing 83 pixels across physical warnings, including 57 correctly marked pixels. Of 26 agreed additions, 23 were correct. Normal appearance around an edge can be misleading when removing thin details. The evidence supports further investigation of removal errors. It does not establish a general cause across products.

This remains an optional experiment on familiar data. Its gains are modest, and the same photos informed the choice of direction. To apply the two-fit comparison to a nonempty mask after the conflict check, reuse the fitted conflict model and healthy validation images.

```python
from joint_edit import fit_transfers, variants, asymmetric

models = fit_transfers(roots, root, valid, conflict)
choices = variants(models, image, mask)
consensus = asymmetric(mask, choices)
```
