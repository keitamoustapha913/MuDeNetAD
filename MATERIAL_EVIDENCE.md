# Learning whether a larger warning contains displaced material

The [earlier review](MATERIAL_BOUNDARY_REVIEW.md) makes the same decision whenever the outlines are identical. It cannot tell whether the proposed extension actually looks like material from the other side of a boundary.

## Training and inference

The [optional neural review](material_evidence.py) uses the boundary direction and position discovered on healthy photographs. For each training photograph it samples two strips matched by column and distance on opposite sides of its estimated cut. It pairs each side with its own texture as a negative example and with the opposite texture as a positive example. A small neural classifier learns the combination of relative side and three pooled texture features. Both directions receive equal representation. No annotations or test images enter the fit.

When the earlier prediction equals the local color warning, the reviewer examines just the pixels the neural transition model proposes to add. The network predicts whether their texture belongs on the opposite side. A positive decision keeps the union. Neither relative mask size nor the fraction of overlapping pixels enters that decision. The color warning requirement and transition proposal mechanism remain engineered. The network can accept a disconnected extension, which could be harmful if two unrelated defects occur together.

## Matched validation test

On healthy validation images, reflect raw pixels across the training median boundary within the discovered interior, once in each direction. Keep the candidate geometry identical for the unchanged and altered images. A simulated color warning occupies the first quarter by column rank. Score the remaining area. The original overlap rule always accepts both members of these pairs. The classifier should reject the original and accept the altered image.

| Collection | Seed | Pairs | Unchanged accepted | Altered accepted | Both decisions correct |
|---|---:|---:|---:|---:|---:|
| Breakfast box | 42 | 124 | 0 | 124 | 124 |
| Breakfast box | 7 | 124 | 0 | 124 | 124 |
| Juice bottle | 42 | 108 | 2 | 92 | 90 |
| Juice bottle | 7 | 108 | 1 | 91 | 90 |

These are synthetic reviewer decisions with candidate locations supplied. The paired test uses a related reflection assumption to training. Real material changes need not follow it. The two directions from each photograph are correlated.

## Benchmark screen

Fresh color, boundary and reviewer fits screened all 1,568 baseline areas at each seed. The only possible change at either seed was breakfast logical 080. The reconstructed prediction again covered 15,902 annotated pixels out of 19,227 predicted, giving 86.00% Dice. This retains the isolated result of the overlap rule. It provides no evidence of an additional benchmark Dice gain. The [screening limitations](MATERIAL_BOUNDARY_REVIEW.md#screening-the-five-collections) still apply. Only two collections supported the original material transition analysis.

## Reproduction

Use the paths from [the inventory setup](LIVE_INVENTORY.md). The first two commands evaluate synthetic changes. The third screens baseline counts. The last runs full inference with exact mask matching and is still pending.

```bash
python -B -m material_evidence_check "${roots[1]}" "${roots[0]}"
python -B -m material_evidence_check --automatic "${roots[1]}" "${roots[0]}"
python -B -m material_boundary_check --learned material_boundary_areas.json "${roots[@]}"
for seed in 42 7
do
    python -B -m material_boundary_review --learned "$seed" "${roots[@]}"
done
```
