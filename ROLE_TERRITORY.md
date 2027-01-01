# How much space belongs to an item in a group?

On breakfast box 056 the inspector identified the two pieces of fruit belonging to an overrepresented type. Its two circular outlines covered 33,293 of 61,634 annotated pixels. The annotation extended into the space around each piece. On 054 the implicated pieces were separated by a correct one. Joining the two circles with one convex outline could incorrectly implicate the middle piece.

## Learning from normal layouts

The [review](role_territory.py) uses the existing inventory model to discover recurring item centers, scale and count. It learns the direction of greatest center variation from healthy training photos and sorts each photo's centers along that direction. This assigns comparable positions to the items even when detection order changes.

During training a pixel inside a detected disk takes the label of the closest center. Other pixels get the background label. A small neural network predicts those labels from the pixel's location relative to the group. At inspection time each pixel in the discovered region is assigned to its most likely item, excluding the background class. The model expands an existing warning into the space assigned to the implicated items. It requires the complete expected count, a confirmed identity conflict, and pixel equality between the incoming mask and reconstructed circles. It cannot change a healthy empty prediction.

Only breakfast boxes met the inventory model's requirements in the five collections. The method uses no named ingredients or supplied coordinates. It assumes that ordering along a dominant axis identifies consistent positions and that disks give useful training examples. The expansion rule was designed after examining benchmark errors.

## Reconstructed warnings

Each pair shows seeds 42 and 7. The screen required agreement with all original pixel counts and reconstructed proposals from the photographs. It does not by itself establish identity with every pixel of the original mask.

| Logical photo | Original Dice | Neural assignment |
|---|---:|---:|
| 054 | 77.93% | 89.01% / 89.48% |
| 056 | 70.07% | 92.91% / 92.75% |
| 057 | 73.90% | 91.61% / 91.35% |

| Assignment rule | Breakfast logical Dice at seed 42 | Seed 7 |
|---|---:|---:|
| Integrated inspector | 92.002% | 92.028% |
| Nearest center on this photo | 92.488% | 92.515% |
| Nearest average center | 92.514% | 92.541% |
| Most frequent owner in training | 92.515% | 92.542% |
| Neural assignment in the discovered region | 92.512% | 92.539% |
| Neural assignment wherever any training disk occurred | 92.525% | 92.553% |

All five alternatives improved all three outlines. The neural model and simpler controls scored similarly. The evidence supports expanding into the space each item can occupy. It does not establish a unique benefit from neural assignment.

## Combined replay

The optional [InventoryInspector](inventory_review.py) checks for an exact role match before the [travel forecast](TRAVEL_FORECAST.md). The [audit](inventory_review_audit.py) refuses to combine independent reports if a collection fits both models. In these data the role review qualified only on boxes and the travel review only on bags. The comparison uses the neural assignment within the discovered region for boxes.

| Five-product pooled Dice | Seed 42 | Seed 7 |
|---|---:|---:|
| Logical | 93.86% | 93.76% |
| Structural | 88.58% | 88.60% |
| Combined | 93.33% | 93.24% |

Each replay of 1,568 photographs improved 50 logical outlines and worsened bag 113 relative to the paired integrated inspector. All 15 pooled targets passed. All 575 good photographs stayed clear and all 561 logical photos had overlap. Physical misses remained at 18 and 19. The evaluation uses development data. The separate live checks test each eligible product against fresh predictions.

## Reproduction

Use the five directories in [inventory setup](LIVE_INVENTORY.md). The live comparison needs the checkpoints from [the paired run](PAIRED_LIVE.md).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m role_territory_check "${roots[1]}" "${roots[0]}" "${roots[@]:2}" | cmp - role_territory_results.txt
python -B -m role_territory_audit role_territory_results.txt
python -B -m inventory_review_audit role_territory_results.txt travel_forecast_results.txt
python -B -m unittest tests.test_role_territory tests.test_inventory_review
for seed in 42 7; do
  python -B -m role_territory_live ".artifacts/five/live-both-$seed" "$seed" 1 "${roots[@]}"
done | cmp - role_territory_live_results.txt
```

## Fresh verification on breakfast boxes

The [two fresh inspections](role_territory_live_results.txt) refitted the inspector and the position model at each seed and checked all 275 photographs per run. Every original area, overlap and predicted area matched its paired checkpoint. Comparing the masks before and after the review found changes only on logical photos 054, 056 and 057. All three improved at both seeds. Each new count triple matched the neural assignment replay exactly. The other 272 masks per run stayed identical, including all healthy and physically damaged examples. This verifies the complete-count identity check separately from the missing-item experiment.
