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
