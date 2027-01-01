# Which positions are empty?

A breakfast box can have several similar items. Highlighting all empty space also marks gaps that occur in a good box. This experiment asks which positions are missing, then removes space occupied by visible items.

The [position model](role_shortage.py) learns from normal layouts. During training we hide one or two of the three detected centers. The network sums features of the remaining centers and predicts the missing positions. Changing the order of the visible centers leaves the sum unchanged. The review requires an existing warning and at least one visible item. Only breakfast boxes qualified across the five products.

On 62 validation layouts, both the network and nearest-center assignment found the exact missing set in all 186 single and 186 double omissions for both seeds. These were simulated omissions of coordinates. The validation images also helped qualify the inventory model. This check provides no evidence of a neural advantage.

## Replaying existing warnings

Six logical warnings qualified per run. The table shows pooled logical Dice across breakfast boxes, including unaffected cases.

| Outline | Seed 42 | Seed 7 |
|---|---:|---:|
| Integrated inspector | 92.0017% | 92.0279% |
| All unoccupied space | 91.2936% | 91.3036% |
| Nearest or neural position alone | 92.1208% | 92.1281% |
| Exclude visible items within compartment (trim) | 92.1883% | 92.1942% |
| Exclude visible items within historical footprints (observed) | 92.2879% | 92.2874% |

The default trim option improved six cases at seed 42 and five at seed 7. The observed option improved five in each run and worsened 062. Its largest gain at seed 42 was on 069, from 72.37% to 87.38%. Outline choice mattered more than the position predictor. No physical or healthy prediction changed. All 15 pooled targets held. This retrospective replay uses the [paired inspector](PAIRED_LIVE.md) directly and excludes other optional inventory reviews.

## Reproduction

Use the directories in [inventory setup](LIVE_INVENTORY.md).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m role_shortage_check "${roots[1]}" "${roots[0]}" "${roots[@]:2}" | cmp - role_shortage_results.txt
python -B -m role_shortage_validation "${roots[1]}" | cmp - role_shortage_validation.txt
python -B -m role_shortage_audit role_shortage_results.txt
python -B -m unittest tests.test_role_shortage tests.test_role_territory tests.test_inventory_review
```

## Verifying the combined review on new predictions

The [fresh evaluation](FIVE_PRODUCT_PROGRESS.md#fresh-breakfast-box-inspections) refitted the inspector and inventory review at both seeds. Each run checked 275 original count triples against the paired checkpoint. All six missing-item changes and three complete-count identity changes matched the replay in annotated area, overlap and predicted area. On the one regression, logical 062, Dice fell from 85.56% to 85.07% at seed 42 and from 86.58% to 85.43% at seed 7. The result reproduces a development comparison on the same photographs.
