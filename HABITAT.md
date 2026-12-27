# Learning where to check surface details across five products

The [earlier patch experiment](RIND.md) only ran where the compartment detector found multiple materials. We replaced that selection step. The new stage fits the same algorithm separately on each product's normal photos. It recovered a bottle stain and a damaged box missed by the earlier stage, with no new good-photo alarms in either run.

## What failed when we shared one network?

We trained one pair of networks on patches sampled across all five collections. Each network learned to identify shuffled combinations of local and surrounding detail. We evaluated each pair on all 1,568 photos, including photos with previous alarms. With a cutoff of 1.5 times the largest normal validation peak per collection, neither run overlapped any of the 432 physical defects. Calibrating separately within groups of similar locations recovered some defects but also produced many false alarms.

| Shared network used alone | Physical photos with overlap A / B | Good photos flagged A / B |
|---|---:|---:|
| One limit per collection | 0 / 0 | 0 / 0 |
| Separate limits within each collection | 10 / 12 | 25 / 16 |

Adding these regional warnings only to empty predictions recovered no further physical defects. Some small groups had very low normal maxima, making modest changes look large. These controls show that shared weights and finer calibration alone did not solve this problem.

## What worked better?

1. Sample every fourth normal training photo in filename order. At four-pixel intervals measure color, texture and edges in 7, 21 and 49 pixel windows. Describe each location by the mean and standard deviation of these measurements over the photos.
2. Cluster locations with similar descriptions into up to eight groups. Positions can belong to the same group even when they are far apart. The clustering receives no coordinates or product names.
3. For each group sum the color variance across photos divided by the typical local color variance plus 25. This favors large, relatively smooth areas whose appearance varies across good photos. Select the highest-scoring group.
4. Sample 512 locations per training image within that group. Train the [patch compatibility network](RIND.md) to recognize shuffled local detail. Each collection has its own weights. A uses starts 42 and 7, B uses 13 and 31.
5. For each connected region of positive scores, sum its scores. Select the region with the largest sum. Require that sum to exceed the largest sum on normal validation images. Also require the photo's peak or its strongest local average to exceed 90% of the corresponding normal maximum. These signals can come from different regions. Preserve earlier nonempty warnings.

The comparison starts from the [tray crack stage](HAIRLINE.md), replacing the earlier compartment-based patch check. The new scoring method, training sample size and inspection area all changed, so the difference cannot be attributed to region discovery alone.

## Results and outline checks

| Physical defect | Marked pixels | Predicted A / B | Overlap A / B |
|---|---:|---:|---:|
| Box 019 | 1,466 | 689 / 689 | 668 / 668 |
| Box 045 | 584 | 887 / 907 | 574 / 574 |
| Box 054 | 772 | 887 / 908 | 729 / 729 |
| Bottle 009 | 379 | 339 / 337 | 338 / 336 |

The previous compartment model already found 045 and 054. The new outlines on 045 lost ten correct pixels in both runs. The other three collections had no changed predictions. Using the sum alone added four and three false alarms. Lowering the confirmation fraction to 80% added one false alarm per run. At 95% the same four warnings remained.

The four-pixel expansion around a predicted region covered the entire bottle stain but included over 2,200 extra pixels. We now compare each proposed pixel with the median color in a five-pixel ring around the proposal. We use Otsu's threshold on color distance and keep the largest separated patch only if the threshold exceeds the 90th percentile in the ring and the 75th percentile inside the mask. Only the bottle qualified. Applying the same trim unconditionally reduced correct overlap on box 019 from 668 pixels to 151.

| Five-product result | Mean structural Dice A / B | Physical misses A / B | Good alarms A / B |
|---|---:|---:|---:|
| Earlier compartment model | 68.58% / 67.77% | 52 / 54 | 2 / 2 |
| New selection, original outlines | 68.78% / 67.96% | 50 / 52 | 2 / 2 |
| Trim all new outlines | 68.76% / 67.95% | 50 / 52 | 2 / 2 |
| Trim isolated changes only | 68.94% / 68.12% | 50 / 52 | 2 / 2 |

Fresh training reproduced the selected untrimmed mask counts for both affected collections. These are retrospective development results. Inspection of benchmark failures influenced the choices of confirmation and trimming rules. The surface grouping is statistical, the compatibility check is neural and the selection rules remain engineered. The experiment does not establish transfer to unseen products or a unified neural solution.

## Reproduce

Run from the repository root in the vision environment. The first commands replay the stored evidence. The final commands regenerate both controls and the selected detector.

```bash
python -m normal_parts.habitat_results
python -m normal_parts.habitat_focus_results
python -m normal_parts.habitat_trim
python -m normal_parts.five_product_audit
python -m unittest tests.test_habitat tests.test_rind tests.test_five_product_audit

roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
python -m normal_parts.habitat_check "$out" "${roots[@]}"
python -m normal_parts.habitat_results "$out"
for root in "${roots[@]}"; do
    python -m normal_parts.habitat_focus "$root" "$out"
done
python -m normal_parts.habitat_focus_results "$out"
python -m normal_parts.habitat_trim "${roots[@]}"
python -m normal_parts.five_product_audit
```
