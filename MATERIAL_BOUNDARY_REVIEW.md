# When a small color warning hides a larger material shift

The weakest logical outline in the five-product replay was breakfast box 080. At both seeds the count immediately before the context stage was zero. The context stage proposed 1,817 pixels, including 1,806 annotated pixels. The following relationship stage kept that count. Its material check returns immediately when any earlier warning exists.

A fresh color-memory fit reproduced those counts. The neural transition model independently estimated the boundary between two materials using healthy training images and calibrated its normal range using healthy validation images. In both fits its displacement band contained 1,674 of the 1,817 color pixels.

## Optional review

The [review](material_boundary_review.py) runs after composition in the aligned camera frame. It first checks whether the entire final mask is identical to the local color warning. It expands that warning only when a larger, independently detected displacement band covers a strict majority of its pixels. The union keeps evidence outside the band. Empty masks stay empty. The gate uses no product names, defect labels or supplied coordinates.

| Outline on 080 | Correct pixels | Predicted pixels | Dice |
|---|---:|---:|---:|
| Color alone | 1,806 | 1,817 | 18.46% |
| Learned band alone | 15,770 | 19,084 | 85.62% |
| Union | 15,902 | 19,227 | 86.00% |

Both seed 42 and seed 7 gave these counts against 17,754 annotated pixels. The union recovered 132 correct pixels outside the band at a cost of 11 extra false positives compared with the band alone.

The majority condition is an engineered decision motivated by a test error. If a separate small defect coincides with a spurious material shift, this review could overestimate its size. The result on this photograph gives no evidence about unseen products.

## Reproduction

Use the five collection paths from [the inventory setup](LIVE_INVENTORY.md). The optional full evaluator fits from photographs, checks pixel identity and reports scores. The original evaluation command remains unchanged.

```bash
for seed in 42 7
do
    python -B -m material_boundary_review "$seed" "${roots[@]}"
done
```

## Screening the five collections

The [area archive](material_boundary_areas.json) contains the final predicted pixel count for each of the 1,568 photographs in each baseline replay through 540c6b4. It contains no annotation counts. The [screen](material_boundary_check.py) refits the two relevant checks from healthy photographs. For a photograph to change, its baseline prediction must be nonempty and have exactly the same area as the fresh color proposal. The screen then applies the overlap test to the reconstructed color mask and transition band. Annotations are loaded only for scoring a candidate after selection.

```bash
python -B -m material_boundary_check material_boundary_areas.json "${roots[@]}"
```

Both seeds returned only breakfast box logical 080. All four other collections returned empty candidate sets. The independently archived color and boundary proposal counts also give the same single candidate at each seed.

Equal area alone cannot prove pixel identity. This screen assumes the original camera frame and uses the reconstructed color outline as a proxy for the matching baseline mask. The full evaluator requires exact mask identity. A fresh baseline evaluation alone cannot validate this extra stage.

If the final mask on 080 is the reproduced color outline, the projected effect on the 83 logical breakfast photographs is as follows.

| Seed | Baseline pooled Dice | Projected pooled Dice | Baseline mean Dice | Projected mean Dice |
|---|---:|---:|---:|---:|
| 42 | 91.54% | 91.67% | 88.54% | 89.35% |
| 7 | 91.57% | 91.71% | 88.80% | 89.61% |

The change improves the outline of an already detected defect. It does not recover an entirely missed photograph.

The [neural review experiment](MATERIAL_EVIDENCE.md) replaces the area and overlap conditions with learned texture evidence.
