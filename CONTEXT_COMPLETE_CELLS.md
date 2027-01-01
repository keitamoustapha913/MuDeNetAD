# Inspecting one photograph from start to finish

The recent pushpin results combined saved pixel counts from multiple experiments. [CompleteCells](context_complete_cells.py) fits the component models and all supplementary checks from healthy images in one process. It accepts a single BGR image at the training resolution and a requested output shape. Inference has no access to the photograph name, product name, evaluation records or annotation. The [evaluation script](context_complete_cells_check.py) reads the annotation after prediction and records which check supplied the mask.

## Which prediction wins?

The first nonempty mask wins in this order.

1. The [brightness control](CONTEXT_GLARE.md) checks for exceptionally bright material at four scales.
2. The [color model](CONTEXT_PALETTE_MERGE.md) identifies abnormal color combinations and narrows the region with unsmoothed evidence.
3. The [cell inspector](CONTEXT_CELL_REVIEW.md) checks occupancy, foreign shapes, missing pieces and deformation.
4. The [direction review](CONTEXT_DIRECTION.md) requires agreement from two separately initialized models before locating a missing or bent tip.
5. The [spatial review](CONTEXT_ABSENCE.md) searches for missing structures that normally stay in place.

This priority order is engineered. The brightness control is statistical. The inspector still depends on a compatible grid and is separate from the [five-product hybrid](FIVE_PRODUCT_PROGRESS.md). Its results cannot establish generalization to unfamiliar products.

## Verification design

We fit the full inspector four times, using the same healthy training and validation splits. The first number identifies the primary training seed. The second identifies the additional direction model. Reversing the pair changes the primary model but uses the same two initializations for direction confirmation.

For the original 42/7 and 7/42 configurations the audit compares the annotated area, predicted area and correct overlap for every photograph with the earlier experiments. This tests the reported metrics. Equal pixel counts do not prove identical mask geometry.

The additional 13/29 and 29/13 configurations test sensitivity to initialization. All runs use the same retrospective set of 310 photographs, including 138 healthy products, 91 logical defects and 81 physical defects.

## Results from direct predictions

All 620 original-seed comparisons matched on all three pixel counts. In every run the component inspector reached 78 logical defects and the spatial review recovered the other 13. All 138 healthy photographs stayed clear. A successful overlap means that at least one predicted pixel was correct.

| Primary / confirmation | Logical Dice | Mean logical Dice | Structural Dice | Mean structural Dice | Combined Dice | Physical overlap |
|---|---:|---:|---:|---:|---:|---:|
| 42 / 7 | 93.629% | 87.983% | 71.484% | 61.839% | 93.302% | 67/81 |
| 7 / 42 | 93.613% | 87.635% | 71.282% | 61.672% | 93.285% | 68/81 |
| 13 / 29 | 93.633% | 88.069% | 69.352% | 59.238% | 93.277% | 65/81 |
| 29 / 13 | 93.630% | 87.995% | 68.881% | 57.646% | 93.276% | 63/81 |

The additional seed pair lost physical coverage while logical coverage held. The high combined score conceals this gap because large logical defects contribute many pixels. No configuration met the 85% structural target.

## Which failures persisted?

The [error report](context_complete_cells_errors.py) compares the four direct predictions per photo. Of 81 damaged products, 63 received some correct overlap in every run, five in only some runs and 13 in none. The persistent misses are 005, 008, 010, 011, 012, 014, 016, 024, 027, 037, 067, 068 and 071.

A missing warning and a misplaced warning need different corrections. Photo 027 had no warning in any run. The direction review on 010 consistently marked 320 pixels with zero overlap against the 300 annotated pixels. On photo 050, all runs found some damage but the best outline still had 754 incorrectly included or omitted pixels. Seven of the ten worst persistent physical errors came from the cell inspector or the direction review. A useful next test is to compare alternate component outlines before a nonempty prediction suppresses further checks.

## Reproduction

Run in the vision environment from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=.artifacts/five/pushpins
for pair in "42 7" "7 42" "13 29" "29 13"
do
    read -r primary confirmation <<< "$pair"
    python -B -m context_complete_cells_check "$root" "$primary" "$confirmation" | cmp - "context_complete_cells_$primary.txt"
done
python -B -m context_complete_cells_audit
python -B -m context_complete_cells_errors
python -B -m unittest tests.test_complete_cells tests.test_registered_absence tests.test_context_direction tests.test_context_glare tests.test_context_palette_merge tests.test_context_cell_review tests.test_context_palette tests.test_context_cells tests.test_context_completion tests.test_context_bend tests.test_context_pairs tests.test_context_tail tests.test_context_unmix
```
